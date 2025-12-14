"""
IA Exploradora com NÍVEIS PROGRESSIVOS.
3x3 → 4x4 → 5x5 → ...

Regras:
- Passo errado (parede ou célula visitada) = MORTE
- Completar perfeito = Subir de nível
"""

import numpy as np
import time
import os
import pickle
import multiprocessing as mp
from multiprocessing import Pool, cpu_count
from pathlib import Path


def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')


class Brain:
    """Rede neural adaptável ao tamanho do grid."""
    
    def __init__(self, grid_size=3, hidden=128):
        # Input: posição (2) + visited (grid_size^2)
        input_size = 2 + grid_size * grid_size
        
        self.grid_size = grid_size
        self.input_size = input_size
        self.hidden = hidden
        
        s = 0.3
        self.w1 = np.random.randn(input_size, hidden).astype(np.float32) * s
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.w2 = np.random.randn(hidden, hidden).astype(np.float32) * s
        self.b2 = np.zeros(hidden, dtype=np.float32)
        self.w3 = np.random.randn(hidden, 4).astype(np.float32) * s
        self.b3 = np.zeros(4, dtype=np.float32)
    
    def forward(self, x):
        h1 = np.maximum(0, x @ self.w1 + self.b1)
        h2 = np.maximum(0, h1 @ self.w2 + self.b2)
        return h2 @ self.w3 + self.b3
    
    def get_params(self):
        return np.concatenate([self.w1.ravel(), self.b1, self.w2.ravel(), self.b2, self.w3.ravel(), self.b3])
    
    def set_params(self, p):
        i = 0
        s = self.input_size * self.hidden
        self.w1 = p[i:i+s].reshape(self.input_size, self.hidden); i += s
        self.b1 = p[i:i+self.hidden]; i += self.hidden
        s = self.hidden * self.hidden
        self.w2 = p[i:i+s].reshape(self.hidden, self.hidden); i += s
        self.b2 = p[i:i+self.hidden]; i += self.hidden
        s = self.hidden * 4
        self.w3 = p[i:i+s].reshape(self.hidden, 4); i += s
        self.b3 = p[i:]
    
    def copy(self):
        new = Brain(self.grid_size, self.hidden)
        new.w1, new.b1 = self.w1.copy(), self.b1.copy()
        new.w2, new.b2 = self.w2.copy(), self.b2.copy()
        new.w3, new.b3 = self.w3.copy(), self.b3.copy()
        return new
    
    def mutate(self, rate=0.15, strength=0.5):
        p = self.get_params()
        mask = np.random.random(len(p)) < rate
        p += np.random.randn(len(p)).astype(np.float32) * strength * mask
        self.set_params(p)
    
    def save(self, filepath):
        """Salva o cérebro."""
        data = {
            'grid_size': self.grid_size,
            'hidden': self.hidden,
            'w1': self.w1, 'b1': self.b1,
            'w2': self.w2, 'b2': self.b2,
            'w3': self.w3, 'b3': self.b3
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
    
    @staticmethod
    def load(filepath):
        """Carrega um cérebro."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        brain = Brain(data['grid_size'], data['hidden'])
        brain.w1, brain.b1 = data['w1'], data['b1']
        brain.w2, brain.b2 = data['w2'], data['b2']
        brain.w3, brain.b3 = data['w3'], data['b3']
        return brain
    
    def expand_for_larger_grid(self, new_grid_size):
        """Expande a rede para um grid maior mantendo conhecimento."""
        new_input_size = 2 + new_grid_size * new_grid_size
        old_input_size = self.input_size
        
        # Criar nova camada de entrada expandida
        new_w1 = np.random.randn(new_input_size, self.hidden).astype(np.float32) * 0.1
        # Copiar pesos existentes
        new_w1[:old_input_size, :] = self.w1
        
        self.grid_size = new_grid_size
        self.input_size = new_input_size
        self.w1 = new_w1


class Env:
    """Ambiente NxN HARDCORE."""
    
    def __init__(self, grid_size=3, n=1):
        self.grid_size = grid_size
        self.n = n
        self.total_cells = grid_size * grid_size
        self.reset()
    
    def reset(self):
        self.pos = np.random.randint(0, self.grid_size, (self.n, 2))
        self.visited = np.zeros((self.n, self.total_cells), dtype=np.float32)
        idx = self.pos[:, 0] * self.grid_size + self.pos[:, 1]
        self.visited[np.arange(self.n), idx] = 1.0
        self.steps = np.zeros(self.n, dtype=np.int32)
        self.cells = np.ones(self.n, dtype=np.int32)
        self.done = np.zeros(self.n, dtype=bool)
        self.dead = np.zeros(self.n, dtype=bool)
        return self._state()
    
    def _state(self):
        pos_norm = self.pos.astype(np.float32) / (self.grid_size - 1)
        return np.hstack([pos_norm, self.visited])
    
    def step(self, actions):
        moves = np.array([[-1,0], [1,0], [0,-1], [0,1]])
        active = ~self.done & ~self.dead
        
        new_pos = self.pos + moves[actions]
        
        # Verificar parede
        hit_wall = (
            (new_pos[:, 0] < 0) | (new_pos[:, 0] >= self.grid_size) |
            (new_pos[:, 1] < 0) | (new_pos[:, 1] >= self.grid_size)
        ) & active
        
        self.pos = np.clip(new_pos, 0, self.grid_size - 1)
        
        # Verificar célula visitada
        idx = self.pos[:, 0] * self.grid_size + self.pos[:, 1]
        was_visited = self.visited[np.arange(self.n), idx]
        stepped_on_visited = (was_visited == 1.0) & active & ~hit_wall
        
        # MATAR
        self.dead = self.dead | hit_wall | stepped_on_visited
        
        alive = active & ~self.dead
        self.steps[active] += 1
        self.visited[np.arange(self.n), idx] = 1.0
        self.cells[alive] += 1
        
        self.done = (self.cells >= self.total_cells) & ~self.dead
        
        return self._state()


# Variáveis globais para multiprocessing
_grid_size = 3
_max_steps = 30


def eval_batch(args):
    """Avalia em todas as posições iniciais."""
    params_list, grid_size, max_steps = args
    scores = []
    
    total_cells = grid_size * grid_size
    optimal_steps = total_cells - 1  # Passos perfeitos
    
    for params in params_list:
        brain = Brain(grid_size)
        brain.set_params(params)
        
        total_score = 0
        
        # Testar em TODAS as posições iniciais
        for start_row in range(grid_size):
            for start_col in range(grid_size):
                env = Env(grid_size, 1)
                env.reset()
                env.pos[0] = [start_row, start_col]
                env.visited = np.zeros((1, total_cells), dtype=np.float32)
                idx = start_row * grid_size + start_col
                env.visited[0, idx] = 1.0
                env.cells[0] = 1
                env.steps[0] = 0
                env.done[0] = False
                env.dead[0] = False
                
                state = env._state()
                
                for _ in range(max_steps):
                    logits = brain.forward(state)
                    action = np.argmax(logits[0])
                    state = env.step(np.array([action]))
                    if env.done[0] or env.dead[0]:
                        break
                
                if env.dead[0]:
                    total_score += env.cells[0] * 10
                elif env.done[0]:
                    extra = env.steps[0] - optimal_steps
                    total_score += 1000 - extra * 50
                else:
                    total_score += env.cells[0] * 10 - 50
        
        scores.append(total_score / total_cells)
    
    return scores


def render_grid(pos, visited, steps, cells, grid_size):
    """Renderiza grid NxN."""
    total = grid_size * grid_size
    print(f"\n  Passo: {steps} | Células: {cells}/{total}")
    
    # Linha superior
    print("  ┌" + "───┬" * (grid_size - 1) + "───┐")
    
    for i in range(grid_size):
        row = "  │"
        for j in range(grid_size):
            idx = i * grid_size + j
            if pos[0] == i and pos[1] == j:
                row += " 🤖│"
            elif visited[idx]:
                row += " ✅│"
            else:
                row += " ⬜│"
        print(row)
        if i < grid_size - 1:
            print("  ├" + "───┼" * (grid_size - 1) + "───┤")
    
    print("  └" + "───┴" * (grid_size - 1) + "───┘")


class LevelTrainer:
    """Treinador com sistema de níveis."""
    
    def __init__(self, start_level=3, pop_size=1000, max_steps=50):
        self.grid_size = start_level
        self.pop_size = pop_size
        self.max_steps = max_steps
        self.brain = Brain(start_level)
        self.best_brain = None
        self.best_score = -9999
        self.gen = 0
        self.num_workers = max(1, cpu_count())
        self.save_dir = Path("saves")
        self.save_dir.mkdir(exist_ok=True)
        
        # Carregar se existir
        self.load_best()
    
    def save_best(self):
        """Salva o melhor cérebro."""
        if self.best_brain:
            path = self.save_dir / f"best_brain_level{self.grid_size}.pkl"
            self.best_brain.save(path)
            print(f"  💾 Salvo: {path}")
    
    def load_best(self):
        """Carrega o melhor cérebro do nível atual."""
        path = self.save_dir / f"best_brain_level{self.grid_size}.pkl"
        if path.exists():
            self.best_brain = Brain.load(path)
            self.brain = self.best_brain.copy()
            print(f"  📂 Carregado: {path}")
            return True
        return False
    
    def get_perfect_score(self):
        """Retorna a pontuação perfeita para o nível atual."""
        return 1000.0  # Completar em passos ótimos = 1000 pts
    
    def train_generation(self):
        """
        Treina uma geração com:
        - Elitismo: mantém top 10% melhores
        - Seleção por torneio: pais melhores geram mais filhos
        - Crossover: combina genes de dois pais
        """
        self.gen += 1
        
        # Se primeira geração ou sem população anterior
        if not hasattr(self, 'population') or self.population is None:
            self.population = []
            for i in range(self.pop_size):
                brain = self.brain.copy()
                if i > 0:
                    brain.mutate(0.2, 0.5)
                self.population.append(brain.get_params())
        
        # Avaliar população atual
        batch_size = max(1, self.pop_size // self.num_workers)
        batches = []
        for i in range(0, self.pop_size, batch_size):
            batch = self.population[i:i+batch_size]
            batches.append((batch, self.grid_size, self.max_steps))
        
        with Pool(self.num_workers) as pool:
            results = pool.map(eval_batch, batches)
        
        scores = []
        for r in results:
            scores.extend(r)
        scores = np.array(scores)
        
        # Estatísticas
        best_idx = np.argmax(scores)
        best_score = scores[best_idx]
        avg = np.mean(scores)
        
        # Atualizar melhor global
        if best_score > self.best_score:
            self.best_score = best_score
            self.best_brain = Brain(self.grid_size)
            self.best_brain.set_params(self.population[best_idx])
            self.brain = self.best_brain.copy()
            self.save_best()
        
        # === CRIAR NOVA GERAÇÃO ===
        
        # Ordenar por pontuação (melhor primeiro)
        sorted_indices = np.argsort(scores)[::-1]
        
        # ELITISMO: manter top 10% sem modificação
        elite_count = max(10, self.pop_size // 10)
        new_population = []
        
        for idx in sorted_indices[:elite_count]:
            new_population.append(self.population[idx].copy())
        
        # SELEÇÃO POR TORNEIO + CROSSOVER para o resto
        while len(new_population) < self.pop_size:
            # Torneio: selecionar 2 pais dos top 30%
            top_30 = sorted_indices[:max(10, self.pop_size // 3)]
            
            parent1_idx = np.random.choice(top_30)
            parent2_idx = np.random.choice(top_30)
            
            parent1 = self.population[parent1_idx]
            parent2 = self.population[parent2_idx]
            
            # CROSSOVER: misturar genes dos pais
            mask = np.random.random(len(parent1)) < 0.5
            child = np.where(mask, parent1, parent2).astype(np.float32)
            
            # MUTAÇÃO
            mutation_mask = np.random.random(len(child)) < 0.15
            child += np.random.randn(len(child)).astype(np.float32) * 0.3 * mutation_mask
            
            new_population.append(child)
        
        self.population = new_population
        
        return best_score, avg
    
    def level_up(self):
        """Sobe de nível."""
        old_size = self.grid_size
        self.grid_size += 1
        
        print(f"\n  🎮 LEVEL UP! {old_size}x{old_size} → {self.grid_size}x{self.grid_size}")
        
        # Expandir rede
        if self.best_brain:
            self.best_brain.expand_for_larger_grid(self.grid_size)
            self.brain = self.best_brain.copy()
        else:
            self.brain = Brain(self.grid_size)
        
        # Reset scores
        self.best_score = -9999
        self.gen = 0
        
        # Tentar carregar save do novo nível
        self.load_best()
    
    def demo(self, speed=0.3):
        """Demonstra o agente."""
        brain = self.best_brain if self.best_brain else self.brain
        
        env = Env(self.grid_size, 1)
        state = env.reset()
        actions = ['⬆️ CIMA', '⬇️ BAIXO', '⬅️ ESQ', '➡️ DIR']
        
        optimal = self.grid_size * self.grid_size - 1
        
        clear_screen()
        print("\n" + "="*50)
        print(f"     💀 NÍVEL {self.grid_size}x{self.grid_size} - PASSOS ÓTIMOS: {optimal}")
        print("="*50)
        render_grid(env.pos[0], env.visited[0], env.steps[0], env.cells[0], self.grid_size)
        time.sleep(speed)
        
        for _ in range(self.max_steps):
            logits = brain.forward(state)
            action = np.argmax(logits[0])
            
            clear_screen()
            print("\n" + "="*50)
            print(f"     💀 NÍVEL {self.grid_size}x{self.grid_size} - PASSOS ÓTIMOS: {optimal}")
            print("="*50)
            print(f"\n  Ação: {actions[action]}")
            
            state = env.step(np.array([action]))
            render_grid(env.pos[0], env.visited[0], env.steps[0], env.cells[0], self.grid_size)
            
            if env.dead[0]:
                print(f"\n  💀 MORREU após {env.cells[0]} células!")
                break
            
            if env.done[0]:
                if env.steps[0] == optimal:
                    print(f"\n  🏆 PERFEITO! {env.steps[0]} passos!")
                else:
                    print(f"\n  ✅ Completou em {env.steps[0]} passos (ótimo: {optimal})")
                break
            
            time.sleep(speed)
        
        return env.steps[0], env.cells[0], env.done[0], env.dead[0]
    
    def run(self, generations_per_level=200):
        """Executa treinamento com progressão de níveis."""
        total_cells = self.grid_size * self.grid_size
        optimal = total_cells - 1
        
        print("\n" + "="*60)
        print(f"     🎮 NÍVEL {self.grid_size}x{self.grid_size} - MODO HARDCORE")
        print("="*60)
        print(f"\n  Total células: {total_cells}")
        print(f"  Passos ótimos: {optimal}")
        print(f"  População: {self.pop_size}")
        print(f"  Workers: {self.num_workers} CPUs")
        print(f"\n  Meta: 1000 pts = completar perfeitamente em TODAS posições")
        print("\n" + "-"*60)
        
        perfect_threshold = 950  # 95% perfeito para subir de nível
        
        for g in range(generations_per_level):
            t0 = time.time()
            best, avg = self.train_generation()
            dt = time.time() - t0
            
            speed = (self.pop_size * self.max_steps) / dt
            
            bar_len = 20
            progress = min(1.0, max(0, self.best_score) / 1000)
            filled = int(bar_len * progress)
            bar = "█" * filled + "░" * (bar_len - filled)
            
            print(
                f"  Gen {self.gen:4d} │ "
                f"Best: {best:6.0f} │ "
                f"Avg: {avg:6.0f} │ "
                f"Record: {self.best_score:6.0f} │ "
                f"{speed:,.0f} sps │ "
                f"[{bar}]"
            )
            
            # Demo a cada 30 gerações
            if self.gen % 30 == 0:
                input("\n  ▶ ENTER para demo...")
                self.demo(speed=0.15)
                input("\n  ▶ ENTER para continuar...")
                print("\n" + "-"*60)
            
            # Checar subida de nível
            if self.best_score >= perfect_threshold:
                print(f"\n  🎉 NÍVEL {self.grid_size}x{self.grid_size} COMPLETO!")
                print(f"  📊 Pontuação: {self.best_score:.0f}/1000")
                
                input("\n  ▶ ENTER para demo final...")
                self.demo(speed=0.2)
                
                input(f"\n  ▶ ENTER para subir para {self.grid_size+1}x{self.grid_size+1}...")
                self.level_up()
                
                # Reiniciar loop para novo nível
                return self.run(generations_per_level)
        
        print(f"\n  ⏱️ Limite de gerações atingido")
        print(f"  🏆 Record: {self.best_score:.0f}")


if __name__ == "__main__":
    mp.freeze_support()
    
    # Carregar melhor IA do 3x3 e expandir para 4x4
    trainer = LevelTrainer(
        start_level=4,      # Agora 4x4!
        pop_size=1000,
        max_steps=50
    )
    
    # Se não existir save do nível 4, usar o do 3 como base
    if not (trainer.save_dir / "best_brain_level4.pkl").exists():
        path_3x3 = trainer.save_dir / "best_brain_level3.pkl"
        if path_3x3.exists():
            from level_trainer import Brain
            brain_3x3 = Brain.load(path_3x3)
            brain_3x3.expand_for_larger_grid(4)
            trainer.brain = brain_3x3.copy()
            trainer.best_brain = brain_3x3
            print("  🔄 Expandido IA do 3x3 → 4x4")
    
    trainer.run(generations_per_level=300)
