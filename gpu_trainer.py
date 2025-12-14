"""
IA Exploradora GPU - MÁXIMO PARALELISMO.
Processa TODOS os agentes e mutações em um único batch.
"""

import torch
import torch.nn.functional as F
import numpy as np
import time
import os
from pathlib import Path


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🖥️ Device: {device}")
if device.type == "cuda":
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    torch.backends.cudnn.benchmark = True


def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')


class MegaBrain:
    """
    Rede neural que processa MILHARES de agentes simultaneamente.
    Usa uma única matriz de pesos aplicada a todos os estados de uma vez.
    """
    
    def __init__(self, grid_size=4, hidden=256):
        self.grid_size = grid_size
        self.input_size = 2 + grid_size * grid_size
        self.hidden = hidden
        
        # Pesos na GPU
        self.w1 = torch.randn(self.input_size, hidden, device=device) * 0.3
        self.b1 = torch.zeros(hidden, device=device)
        self.w2 = torch.randn(hidden, hidden, device=device) * 0.3
        self.b2 = torch.zeros(hidden, device=device)
        self.w3 = torch.randn(hidden, 4, device=device) * 0.3
        self.b3 = torch.zeros(4, device=device)
    
    def forward(self, x):
        """x: [n_agents, input_size] -> [n_agents, 4]"""
        h1 = F.relu(x @ self.w1 + self.b1)
        h2 = F.relu(h1 @ self.w2 + self.b2)
        return h2 @ self.w3 + self.b3
    
    def get_params(self):
        return torch.cat([self.w1.view(-1), self.b1, self.w2.view(-1), self.b2, self.w3.view(-1), self.b3])
    
    def set_params(self, p):
        i = 0
        s = self.input_size * self.hidden
        self.w1 = p[i:i+s].view(self.input_size, self.hidden); i += s
        self.b1 = p[i:i+self.hidden]; i += self.hidden
        s = self.hidden * self.hidden
        self.w2 = p[i:i+s].view(self.hidden, self.hidden); i += s
        self.b2 = p[i:i+self.hidden]; i += self.hidden
        s = self.hidden * 4
        self.w3 = p[i:i+s].view(self.hidden, 4); i += s
        self.b3 = p[i:]
    
    def copy(self):
        new = MegaBrain(self.grid_size, self.hidden)
        new.w1 = self.w1.clone()
        new.b1 = self.b1.clone()
        new.w2 = self.w2.clone()
        new.b2 = self.b2.clone()
        new.w3 = self.w3.clone()
        new.b3 = self.b3.clone()
        return new
    
    def mutate(self, rate=0.15, strength=0.3):
        params = self.get_params()
        mask = torch.rand_like(params) < rate
        params = params + torch.randn_like(params) * strength * mask
        self.set_params(params)
    
    def save(self, path):
        torch.save({
            'grid_size': self.grid_size,
            'hidden': self.hidden,
            'params': self.get_params()
        }, path)
    
    @classmethod
    def load(cls, path):
        data = torch.load(path, map_location=device, weights_only=False)
        brain = cls(data['grid_size'], data['hidden'])
        brain.set_params(data['params'])
        return brain


class VectorEnv:
    """Ambiente MASSIVAMENTE paralelo na GPU."""
    
    def __init__(self, grid_size, n_agents):
        self.grid_size = grid_size
        self.n = n_agents
        self.total_cells = grid_size * grid_size
        self.moves = torch.tensor([[-1,0], [1,0], [0,-1], [0,1]], device=device, dtype=torch.long)
        self.arange = torch.arange(n_agents, device=device)
    
    def reset(self, start_positions=None):
        """
        start_positions: tensor [n_agents, 2] ou None para random.
        """
        if start_positions is not None:
            self.pos = start_positions.clone()
        else:
            self.pos = torch.randint(0, self.grid_size, (self.n, 2), device=device)
        
        self.visited = torch.zeros(self.n, self.total_cells, device=device)
        idx = self.pos[:, 0] * self.grid_size + self.pos[:, 1]
        self.visited[self.arange, idx] = 1.0
        
        self.steps = torch.zeros(self.n, dtype=torch.long, device=device)
        self.cells = torch.ones(self.n, dtype=torch.long, device=device)
        self.done = torch.zeros(self.n, dtype=torch.bool, device=device)
        self.dead = torch.zeros(self.n, dtype=torch.bool, device=device)
        
        return self._state()
    
    def _state(self):
        pos_norm = self.pos.float() / max(1, self.grid_size - 1)
        return torch.cat([pos_norm, self.visited], dim=1)
    
    def step(self, actions):
        active = ~self.done & ~self.dead
        
        new_pos = self.pos + self.moves[actions]
        
        hit_wall = (
            (new_pos[:, 0] < 0) | (new_pos[:, 0] >= self.grid_size) |
            (new_pos[:, 1] < 0) | (new_pos[:, 1] >= self.grid_size)
        ) & active
        
        self.pos = torch.clamp(new_pos, 0, self.grid_size - 1)
        
        idx = self.pos[:, 0] * self.grid_size + self.pos[:, 1]
        was_visited = self.visited[self.arange, idx] == 1.0
        stepped_visited = was_visited & active & ~hit_wall
        
        self.dead = self.dead | hit_wall | stepped_visited
        
        alive = active & ~self.dead
        self.steps[active] += 1
        self.visited[self.arange, idx] = 1.0
        self.cells[alive] += 1
        
        self.done = (self.cells >= self.total_cells) & ~self.dead
        
        return self._state()
    
    def get_scores(self, optimal_steps):
        """Calcula pontuação de todos os agentes."""
        scores = torch.zeros(self.n, device=device)
        
        # Mortos
        dead_mask = self.dead
        scores[dead_mask] = self.cells[dead_mask].float() * 10
        
        # Completaram
        done_mask = self.done
        extra_steps = self.steps[done_mask] - optimal_steps
        scores[done_mask] = 1000 - extra_steps.float() * 50
        
        # Nem morreram nem completaram (timeout)
        other_mask = ~dead_mask & ~done_mask
        scores[other_mask] = self.cells[other_mask].float() * 10 - 50
        
        return scores


class MegaTrainer:
    """
    Treinador que usa 100% da GPU.
    Processa TODOS os agentes com UMA ÚNICA rede por vez.
    """
    
    def __init__(self, grid_size=4, n_agents=10000, hidden=256, max_steps=50):
        self.grid_size = grid_size
        self.n_agents = n_agents  # Agentes por avaliação
        self.hidden = hidden
        self.max_steps = max_steps
        self.total_cells = grid_size * grid_size
        self.optimal_steps = self.total_cells - 1
        
        self.brain = MegaBrain(grid_size, hidden)
        self.best_brain = None
        self.best_score = -9999
        self.gen = 0
        
        self.save_dir = Path("saves")
        self.save_dir.mkdir(exist_ok=True)
        self.load_best()
    
    def save_best(self):
        if self.best_brain:
            path = self.save_dir / f"mega_level{self.grid_size}.pt"
            self.best_brain.save(path)
    
    def load_best(self):
        path = self.save_dir / f"mega_level{self.grid_size}.pt"
        if path.exists():
            self.best_brain = MegaBrain.load(path)
            self.brain = self.best_brain.copy()
            print(f"  📂 Carregado: {path}")
            return True
        return False
    
    @torch.no_grad()
    def evaluate(self, brain):
        """
        Avalia uma rede com MILHARES de agentes em paralelo.
        Cada agente começa em uma posição randomica.
        """
        env = VectorEnv(self.grid_size, self.n_agents)
        state = env.reset()
        
        for step in range(self.max_steps):
            logits = brain.forward(state)
            actions = logits.argmax(dim=1)
            state = env.step(actions)
            
            # Parar se todos terminaram
            if (env.done | env.dead).all():
                break
        
        return env.get_scores(self.optimal_steps).mean().item()
    
    @torch.no_grad()
    def evaluate_all_positions(self, brain, agents_per_pos=100):
        """Avalia em TODAS as posições iniciais."""
        total_score = 0.0
        n_positions = self.total_cells
        
        for pos in range(n_positions):
            row = pos // self.grid_size
            col = pos % self.grid_size
            
            env = VectorEnv(self.grid_size, agents_per_pos)
            start_pos = torch.zeros(agents_per_pos, 2, dtype=torch.long, device=device)
            start_pos[:, 0] = row
            start_pos[:, 1] = col
            state = env.reset(start_pos)
            
            for step in range(self.max_steps):
                logits = brain.forward(state)
                actions = logits.argmax(dim=1)
                state = env.step(actions)
                if (env.done | env.dead).all():
                    break
            
            total_score += env.get_scores(self.optimal_steps).mean().item()
        
        return total_score / n_positions
    
    def train_generation(self, n_mutations=100):
        """
        Treina uma geração com:
        - Elitismo: mantém top 20% melhores
        - Crossover: combina genes de dois pais
        - Seleção por torneio
        """
        self.gen += 1
        
        # Se primeira geração, inicializar população
        if not hasattr(self, 'population') or self.population is None:
            self.population = []
            for i in range(n_mutations):
                brain = self.brain.copy()
                if i > 0:
                    brain.mutate(0.2, 0.5)
                self.population.append(brain)
        
        # Avaliar toda a população
        scores = []
        for brain in self.population:
            score = self.evaluate(brain)
            scores.append(score)
        
        scores = torch.tensor(scores, device=device)
        
        # Estatísticas
        best_idx = scores.argmax().item()
        best_score = scores[best_idx].item()
        avg_score = scores.mean().item()
        
        # Atualizar melhor global
        if best_score > self.best_score:
            self.best_score = best_score
            self.best_brain = self.population[best_idx].copy()
            self.brain = self.best_brain.copy()
            self.save_best()
            print("  💾", end="")
        
        # === CRIAR NOVA GERAÇÃO ===
        sorted_indices = scores.argsort(descending=True)
        
        # ELITISMO: manter top 20% sem modificação
        elite_count = max(5, n_mutations // 5)
        new_population = []
        
        for i in range(elite_count):
            idx = sorted_indices[i].item()
            new_population.append(self.population[idx].copy())
        
        # CROSSOVER + MUTAÇÃO para o resto
        top_30_pct = sorted_indices[:max(5, n_mutations // 3)]
        
        while len(new_population) < n_mutations:
            # Selecionar 2 pais dos top 30%
            p1_idx = top_30_pct[torch.randint(len(top_30_pct), (1,)).item()].item()
            p2_idx = top_30_pct[torch.randint(len(top_30_pct), (1,)).item()].item()
            
            parent1 = self.population[p1_idx]
            parent2 = self.population[p2_idx]
            
            # Crossover: misturar parâmetros
            child = parent1.copy()
            p1_params = parent1.get_params()
            p2_params = parent2.get_params()
            
            mask = torch.rand(len(p1_params), device=device) < 0.5
            child_params = torch.where(mask, p1_params, p2_params)
            child.set_params(child_params)
            
            # Mutação
            child.mutate(0.1, 0.3)
            
            new_population.append(child)
        
        self.population = new_population
        
        return best_score, avg_score
    
    def demo(self, speed=0.15):
        """Demo visual."""
        brain = self.best_brain if self.best_brain else self.brain
        
        env = VectorEnv(self.grid_size, 1)
        state = env.reset()
        
        actions_names = ['⬆️ UP', '⬇️ DOWN', '⬅️ LEFT', '➡️ RIGHT']
        
        clear_screen()
        print(f"\n{'='*50}")
        print(f"  🎮 LEVEL {self.grid_size}x{self.grid_size} | Ótimo: {self.optimal_steps} passos")
        print(f"{'='*50}")
        self._render(env)
        time.sleep(speed)
        
        for _ in range(self.max_steps):
            with torch.no_grad():
                logits = brain.forward(state)
                action = logits.argmax(dim=1)
            
            clear_screen()
            print(f"\n{'='*50}")
            print(f"  🎮 LEVEL {self.grid_size}x{self.grid_size} | Ótimo: {self.optimal_steps} passos")
            print(f"{'='*50}")
            print(f"\n  Ação: {actions_names[action.item()]}")
            
            state = env.step(action)
            self._render(env)
            
            if env.dead[0]:
                print(f"\n  💀 MORREU! ({env.cells[0].item()} células)")
                break
            if env.done[0]:
                s = env.steps[0].item()
                print(f"\n  🏆 PERFEITO!" if s == self.optimal_steps else f"\n  ✅ Completou em {s} passos")
                break
            
            time.sleep(speed)
    
    def _render(self, env):
        pos = env.pos[0].cpu().numpy()
        visited = env.visited[0].cpu().numpy()
        
        print(f"\n  Passo: {env.steps[0].item()} | Células: {env.cells[0].item()}/{self.total_cells}")
        print("  ┌" + "───┬" * (self.grid_size - 1) + "───┐")
        
        for i in range(self.grid_size):
            row = "  │"
            for j in range(self.grid_size):
                idx = i * self.grid_size + j
                if pos[0] == i and pos[1] == j:
                    row += " 🤖│"
                elif visited[idx]:
                    row += " ✅│"
                else:
                    row += " ⬜│"
            print(row)
            if i < self.grid_size - 1:
                print("  ├" + "───┼" * (self.grid_size - 1) + "───┤")
        print("  └" + "───┴" * (self.grid_size - 1) + "───┘")
    
    def run(self, generations=300, mutations_per_gen=100):
        """Executa treinamento."""
        print(f"\n{'='*60}")
        print(f"  🚀 MEGA GPU TRAINER - LEVEL {self.grid_size}x{self.grid_size}")
        print(f"{'='*60}")
        print(f"  Agentes por avaliação: {self.n_agents:,}")
        print(f"  Mutações por geração: {mutations_per_gen}")
        print(f"  Hidden: {self.hidden} | Ótimo: {self.optimal_steps} passos")
        print(f"  Device: {device}")
        print(f"\n{'-'*60}")
        
        for g in range(generations):
            t0 = time.time()
            best, avg = self.train_generation(mutations_per_gen)
            dt = time.time() - t0
            
            total_steps = mutations_per_gen * self.n_agents * self.max_steps
            speed = total_steps / dt
            
            bar_len = 20
            progress = min(1.0, max(0, self.best_score) / 1000)
            bar = "█" * int(bar_len * progress) + "░" * (bar_len - int(bar_len * progress))
            
            print(
                f"  Gen {self.gen:4d} │ "
                f"Best: {best:5.0f} │ "
                f"Avg: {avg:5.0f} │ "
                f"Record: {self.best_score:5.0f} │ "
                f"{speed/1e6:.1f}M/s │ "
                f"[{bar}]"
            )
            
            if self.gen % 25 == 0:
                input("\n  ▶ ENTER para demo...")
                self.demo(0.1)
                input("\n  ▶ ENTER para continuar...")
                print(f"\n{'-'*60}")
            
            if self.best_score >= 900:
                print(f"\n  🎉 NÍVEL COMPLETO! Score: {self.best_score:.0f}")
                self.demo(0.15)
                break


if __name__ == "__main__":
    trainer = MegaTrainer(
        grid_size=4,
        n_agents=100000,   # 100k agentes por avaliação!
        hidden=512,        # 512 neurônios!
        max_steps=50
    )
    trainer.run(generations=300, mutations_per_gen=50)


