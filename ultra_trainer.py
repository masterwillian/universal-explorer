"""
IA Exploradora GPU - ULTRA PARALELO.
Processa TODAS as mutações + agentes em UM ÚNICO forward pass.
"""

import torch
import torch.nn.functional as F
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


class BatchBrain:
    """
    Rede que processa MÚLTIPLAS redes em paralelo.
    Cada "mutação" é uma dimensão extra no batch.
    AGORA COM 3 CAMADAS HIDDEN!
    """
    
    def __init__(self, grid_size=4, hidden=256, n_networks=50):
        self.grid_size = grid_size
        self.input_size = 25 + 4 + 2 # 25(Local) + 4(Valid) + 2(GPS) = 31 INPUTS
        self.hidden = hidden
        self.n_networks = n_networks
        
        # Pesos para TODAS as redes: [n_networks, input, hidden]
        self.w1 = torch.randn(n_networks, self.input_size, hidden, device=device) * 0.3
        self.b1 = torch.zeros(n_networks, hidden, device=device)
        self.w2 = torch.randn(n_networks, hidden, hidden, device=device) * 0.3
        self.b2 = torch.zeros(n_networks, hidden, device=device)
        self.w3 = torch.randn(n_networks, hidden, 4, device=device) * 0.3
        self.b3 = torch.zeros(n_networks, 4, device=device)
    
    def forward(self, x):
        """
        x: [n_networks, n_agents, input_size]
        return: [n_networks, n_agents, 4]
        """
        h1 = F.relu(torch.bmm(x, self.w1) + self.b1.unsqueeze(1))
        h2 = F.relu(torch.bmm(h1, self.w2) + self.b2.unsqueeze(1))
        return torch.bmm(h2, self.w3) + self.b3.unsqueeze(1)
    

    
    def get_single_params(self, idx):
        """Retorna parâmetros de uma única rede."""
        return torch.cat([
            self.w1[idx].view(-1), self.b1[idx],
            self.w2[idx].view(-1), self.b2[idx],
            self.w3[idx].view(-1), self.b3[idx]
        ])
    
    def set_single_params(self, idx, p):
        """Define parâmetros de uma única rede."""
        i = 0
        s = self.input_size * self.hidden
        self.w1[idx] = p[i:i+s].view(self.input_size, self.hidden); i += s
        self.b1[idx] = p[i:i+self.hidden]; i += self.hidden
        s = self.hidden * self.hidden
        self.w2[idx] = p[i:i+s].view(self.hidden, self.hidden); i += s
        self.b2[idx] = p[i:i+self.hidden]; i += self.hidden
        s = self.hidden * 4
        self.w3[idx] = p[i:i+s].view(self.hidden, 4); i += s
        self.b3[idx] = p[i:]
    
    def mutate_all(self, base_idx=0, rate=0.15, strength=0.3):
        """Cria mutações a partir de uma rede base."""
        base_params = self.get_single_params(base_idx)
        
        for i in range(self.n_networks):
            if i == 0:
                # Manter a base intacta
                self.set_single_params(i, base_params.clone())
            else:
                # Mutar
                params = base_params.clone()
                mask = torch.rand_like(params) < rate
                params += torch.randn_like(params) * strength * mask
                self.set_single_params(i, params)
    
    def apply_elitism_crossover(self, scores, elite_pct=0.3, mutation_rate=0.1, mutation_strength=0.3, inject_random=0):
        """
        Aplica elitismo e crossover baseado nos scores.
        inject_random: quantidade de redes aleatórias para injetar (diversidade)
        """
        sorted_indices = scores.argsort(descending=True)
        n_elite = max(2, int(self.n_networks * elite_pct))
        
        # Salvar parâmetros dos elites
        elite_params = []
        for i in range(n_elite):
            idx = sorted_indices[i].item()
            elite_params.append(self.get_single_params(idx).clone())
        
        # Top 30% para crossover
        top_30_indices = sorted_indices[:max(2, self.n_networks // 3)]
        top_30_params = [self.get_single_params(idx.item()).clone() for idx in top_30_indices]
        
        # Criar nova geração
        new_idx = 0
        
        # Elites sem modificação
        for params in elite_params:
            self.set_single_params(new_idx, params)
            new_idx += 1
        
        # Injetar redes aleatórias para diversidade
        for _ in range(inject_random):
            if new_idx >= self.n_networks:
                break
            random_params = torch.randn(len(elite_params[0]), device=device) * 0.5
            self.set_single_params(new_idx, random_params)
            new_idx += 1
        
        # Resto com crossover + mutação
        while new_idx < self.n_networks:
            p1 = top_30_params[torch.randint(len(top_30_params), (1,)).item()]
            p2 = top_30_params[torch.randint(len(top_30_params), (1,)).item()]
            
            # Crossover
            mask = torch.rand(len(p1), device=device) < 0.5
            child = torch.where(mask, p1, p2)
            
            # Mutação ADAPTATIVA
            mut_mask = torch.rand_like(child) < mutation_rate
            child += torch.randn_like(child) * mutation_strength * mut_mask
            
            self.set_single_params(new_idx, child)
            new_idx += 1
    
    def apply_openai_es(self, scores, learning_rate=0.01, sigma=0.1):
        """
        OpenAI ES: Usa os scores para DIRECIONAR a evolução.
        
        Em vez de mutação aleatória, estima o gradiente baseado em:
        - Quais redes tiveram bons scores (reforça essas direções)
        - Quais tiveram scores ruins (evita essas direções)
        
        Isso é MUITO mais eficiente que mutação pura!
        """
        # Normalizar scores para ter média 0 e std 1
        scores_normalized = (scores - scores.mean()) / (scores.std() + 1e-8)
        
        # Pegar parâmetros da melhor rede como centro
        best_idx = scores.argmax().item()
        center_params = self.get_single_params(best_idx).clone()
        
        # Calcular "gradiente" baseado nos scores
        # Redes com score alto puxam o centro na sua direção
        gradient = torch.zeros_like(center_params)
        
        for i in range(self.n_networks):
            params_i = self.get_single_params(i)
            diff = params_i - center_params  # Direção desta rede
            gradient += scores_normalized[i] * diff  # Pondera pela qualidade
        
        gradient /= (self.n_networks * sigma)
        
        # Atualizar centro na direção do gradiente
        new_center = center_params + learning_rate * gradient
        
        # Redistribuir redes ao redor do novo centro
        for i in range(self.n_networks):
            if i == 0:
                # Manter o centro puro
                self.set_single_params(i, new_center)
            else:
                # Adicionar ruído gaussiano ao redor do centro
                noise = torch.randn_like(new_center) * sigma
                self.set_single_params(i, new_center + noise)
    
    def tournament_selection(self, scores, tournament_size=5):
        """
        Tournament Selection: Seleciona pais através de torneios.
        
        Em vez de sempre pegar os melhores, faz competições entre grupos.
        Isso mantém mais diversidade genética!
        """
        selected_indices = []
        
        for _ in range(self.n_networks):
            # Escolher candidatos aleatórios para o torneio
            candidates = torch.randint(0, self.n_networks, (tournament_size,))
            # O vencedor é quem tem maior score
            winner_local = scores[candidates].argmax()
            winner_global = candidates[winner_local].item()
            selected_indices.append(winner_global)
        
        return selected_indices
    
    def save_best(self, path, idx):
        """Salva a melhor rede."""
        torch.save({
            'grid_size': self.grid_size,
            'hidden': self.hidden,
            'params': self.get_single_params(idx)
        }, path)
    
    def load_best(self, path):
        """Carrega rede e distribui para todas."""
        if path.exists():
            data = torch.load(path, map_location=device, weights_only=False)
            params = data['params']
            for i in range(self.n_networks):
                self.set_single_params(i, params.clone())
            return True
        return False


class BatchEnv:
    """
    Ambiente para MÚLTIPLAS redes x MÚLTIPLOS agentes.
    Shape: [n_networks, n_agents, ...]
    """
    
    def __init__(self, grid_size, n_networks, n_agents):
        self.grid_size = grid_size
        self.n_nets = n_networks
        self.n_agents = n_agents
        self.total_cells = grid_size * grid_size
        self.moves = torch.tensor([[-1,0], [1,0], [0,-1], [0,1]], device=device)
    
    def reset(self):
        """Reset todos os ambientes."""
        self.pos = torch.randint(0, self.grid_size, (self.n_nets, self.n_agents, 2), device=device)
        self.visited = torch.zeros(self.n_nets, self.n_agents, self.total_cells, device=device)
        
        # Marcar posição inicial como visitada
        idx = self.pos[:, :, 0] * self.grid_size + self.pos[:, :, 1]
        for n in range(self.n_nets):
            self.visited[n, torch.arange(self.n_agents, device=device), idx[n]] = 1.0
        
        self.steps = torch.zeros(self.n_nets, self.n_agents, dtype=torch.long, device=device)
        self.cells = torch.ones(self.n_nets, self.n_agents, dtype=torch.long, device=device)
        self.done = torch.zeros(self.n_nets, self.n_agents, dtype=torch.bool, device=device)
        self.dead = torch.zeros(self.n_nets, self.n_agents, dtype=torch.bool, device=device)
        
        return self._state()
    
    def _state(self):
        """
        Retorna estado: [n_nets, n_agents, 29]
        Universal Vision: 5x5 Local Grid + 4 Valid Moves
        """
        # 1. Local Vision (5x5)
        # Pad grid with -1 (Walls)
        # Visited map: 0=Empty, 1=Visited
        # Final Map: -1=Wall, 0=Empty, 1=Visited
        
        pad = 2
        padded_size = self.grid_size + 2 * pad
        
        # Criar mapa base para todo o batch
        # [n_nets, grid, grid]
        visited_map = self.visited.view(self.n_nets, self.n_agents, self.grid_size, self.grid_size)
        
        # Padded map: [n_nets, n_agents, padded_size, padded_size]
        padded_map = torch.full((self.n_nets, self.n_agents, padded_size, padded_size), -1.0, device=device)
        padded_map[:, :, pad:pad+self.grid_size, pad:pad+self.grid_size] = visited_map
        
        # Extrair crops 5x5
        # Precisamos vetorizar isso.
        # Unfold é útil para sliding windows, mas aqui é por agente.
        # Vamos usar gather.
        
        # Coordenadas do centro (agente) no padded map
        center_x = self.pos[:, :, 0] + pad
        center_y = self.pos[:, :, 1] + pad
        
        # Gerar offsets relativos 5x5 (-2 a +2)
        # grid 5x5 flattened indices: 0..24
        # i = (0..4) - 2, j = (0..4) - 2
        
        crops = []
        for i in range(-2, 3):
            for j in range(-2, 3):
                # coords: [n_nets, n_agents]
                sample_x = center_x + i
                sample_y = center_y + j
                
                # index flattened para gather
                # idx = x * W + y
                flat_idx = sample_x * padded_size + sample_y
                
                # Gather flattenado
                padding_flat = padded_map.view(self.n_nets, self.n_agents, -1)
                val = torch.gather(padding_flat, 2, flat_idx.unsqueeze(2))
                crops.append(val)
        
        local_vision = torch.cat(crops, dim=2)  # [n_nets, n_agents, 25]
        
        # 2. Valid Moves (Idem anterior)
        valid_moves = torch.zeros(self.n_nets, self.n_agents, 4, device=device)
        for i, move in enumerate(self.moves):
            p = self.pos + move
            in_bounds = (
                (p[:, :, 0] >= 0) & (p[:, :, 0] < self.grid_size) &
                (p[:, :, 1] >= 0) & (p[:, :, 1] < self.grid_size)
            )
            # Check visited valid
            p_safe = torch.clamp(p, 0, self.grid_size - 1)
            idx = p_safe[:, :, 0] * self.grid_size + p_safe[:, :, 1]
            is_visited = torch.gather(self.visited, 2, idx.unsqueeze(2)).squeeze(2) == 1.0
            
            valid_moves[:, :, i] = (in_bounds & ~is_visited).float()

        # 3. GPS (Posição Normalizada)
        # Ajuda a saber onde está no mapa global (0,0 a 1,1)
        # Isso é agnóstico ao tamanho do grid se normalizado.
        pos_norm = self.pos.float() / max(1, self.grid_size - 1)
        
        return torch.cat([local_vision, valid_moves, pos_norm], dim=2)
    
    def step(self, actions):
        """
        actions: [n_networks, n_agents]
        """
        active = ~self.done & ~self.dead
        
        # Expandir moves para batch
        move = self.moves[actions]  # [n_nets, n_agents, 2]
        new_pos = self.pos + move
        
        # Parede
        hit_wall = (
            (new_pos[:, :, 0] < 0) | (new_pos[:, :, 0] >= self.grid_size) |
            (new_pos[:, :, 1] < 0) | (new_pos[:, :, 1] >= self.grid_size)
        ) & active
        
        self.pos = torch.clamp(new_pos, 0, self.grid_size - 1)
        
        # Célula visitada
        idx = self.pos[:, :, 0] * self.grid_size + self.pos[:, :, 1]
        
        was_visited = torch.zeros_like(active)
        for n in range(self.n_nets):
            was_visited[n] = self.visited[n, torch.arange(self.n_agents, device=device), idx[n]] == 1.0
        
        stepped_visited = was_visited & active & ~hit_wall
        
        self.dead = self.dead | hit_wall | stepped_visited
        
        alive = active & ~self.dead
        self.steps[active] += 1
        
        for n in range(self.n_nets):
            self.visited[n, torch.arange(self.n_agents, device=device), idx[n]] = 1.0
        
        self.cells[alive] += 1
        self.done = (self.cells >= self.total_cells) & ~self.dead
        
        return self._state()
    
    def get_scores(self, phase="coverage"):
        """Retorna scores: [n_networks]
        
        Phase 1 (Coverage): Reward = cells * 10 (simples, foco em preencher)
        Phase 2 (Efficiency): Reward = 1000 - extra_steps * 10 (foco em otimizar)
        """
        scores = torch.zeros(self.n_nets, self.n_agents, device=device)
        
        if phase == "coverage":
            # FASE 1: Só importa quantas células visitou
            # Bonus grande para quem completa
            scores = self.cells.float() * 10
            scores[self.done] += 500  # Bonus por completar
        else:
            # FASE 2: Eficiência (após dominar cobertura)
            optimal = self.total_cells - 1
            scores[self.dead] = self.cells[self.dead].float() * 5
            
            done_mask = self.done
            extra = self.steps[done_mask] - optimal
            scores[done_mask] = 1000 - extra.float() * 10
            
            other = ~self.dead & ~self.done
            scores[other] = self.cells[other].float() * 10
        
        return scores.mean(dim=1)  # Média por agente


class UltraTrainer:
    """Treinador ULTRA paralelo - Universal Explorer v2."""
    
    def __init__(self, min_grid=3, max_grid=10, n_networks=50, n_agents=5000, hidden=256, max_steps=200):
        self.min_grid = min_grid
        self.max_grid = max_grid
        self.current_level = min_grid  # Começa no menor
        self.n_networks = n_networks
        self.n_agents = n_agents
        self.hidden = hidden
        self.max_steps = max_steps
        self.phase = "coverage"  # Phase 1
        
        # Brain com grid máximo (input size é fixo: 31)
        self.brain = BatchBrain(max_grid, hidden, n_networks)
        self.best_score = -9999
        self.gen = 0
        
        # Controle de estagnação
        self.gens_sem_melhoria = 0
        self.mutation_rate = 0.15
        self.mutation_strength = 0.35
        
        # Backup system
        self.save_dir = Path("saves")
        self.save_dir.mkdir(exist_ok=True)
        self.save_path = self.save_dir / "universal.pt"
        self.best_save_path = self.save_dir / "universal_best.pt"
        
        # Tracking por nível
        self.level_records = {}
        
        self.load_best()
    
    def save_best(self, idx):
        self.brain.save_best(self.save_path, idx)
    
    def load_best(self):
        if self.brain.load_best(self.save_path):
            print(f"  📂 Carregado: {self.save_path}")
            return True
        return False
        
    @torch.no_grad()
    def train_generation(self):
        """Treina UMA geração com avaliação em MÚLTIPLOS grids.
        
        Isso previne que mutações sortudas dominem - a IA precisa
        ter performance CONSISTENTE em todos os tamanhos de grid.
        """
        self.gen += 1
        
        # MULTI-GRID EVALUATION: Testar em TODOS os tamanhos
        # Isso garante aprendizado REAL, não sorte
        accumulated_scores = torch.zeros(self.n_networks, device=device)
        grids_tested = 0
        
        for grid_size in range(self.min_grid, self.current_level + 1):
            # Criar ambiente para este grid
            env = BatchEnv(grid_size, self.n_networks, self.n_agents)
            state = env.reset()
            
            # DYNAMIC MAX_STEPS: Baseado no tamanho do grid
            # Grid NxN precisa de pelo menos N² passos para preencher
            # Damos margem extra para ela aprender a otimizar
            dynamic_max_steps = grid_size * grid_size * 2  # 2x o mínimo necessário
            
            # Simular
            for step in range(dynamic_max_steps):
                logits = self.brain.forward(state)
                actions = logits.argmax(dim=2)
                state = env.step(actions)
                
                if (env.done | env.dead).all():
                    break
            
            # Acumular scores
            scores = env.get_scores(self.phase)
            accumulated_scores += scores
            grids_tested += 1
        
        # Média dos scores em todos os grids
        scores = accumulated_scores / grids_tested
        
        current_mut_rate = self.mutation_rate
        current_mut_strength = self.mutation_strength
        
        best_idx = scores.argmax().item()
        best_score = scores[best_idx].item()
        avg_score = scores.mean().item()
        
        if best_score > self.best_score:
            self.best_score = best_score
            self.save_best(best_idx)
            self.gens_sem_melhoria = 0
            self.mutation_rate = 0.15  # Reset balanceado
            self.mutation_strength = 0.35
            print("  💾", end="")
        else:
            self.gens_sem_melhoria += 1
        
        # ══════════════════════════════════════════════════════════════
        # SISTEMA DE MUTAÇÃO ADAPTATIVA POR FASE
        # ══════════════════════════════════════════════════════════════
        # Fase 1 (Gen 1-50):   Exploração forte - mutação alta
        # Fase 2 (Gen 51-150): Transição - ES + mutação média
        # Fase 3 (Gen 151+):   Refinamento - ES dominante, mutação mínima
        # ══════════════════════════════════════════════════════════════
        
        if self.gen <= 50:
            # FASE 1: Exploração - mutação forte para descobrir boas regiões
            es_frequency = 4  # ES a cada 4 gens
            base_mut_rate = 0.20
            base_mut_strength = 0.40
            pulse_enabled = True
        elif self.gen <= 150:
            # FASE 2: Transição - aumentar ES, reduzir mutação
            es_frequency = 3  # ES a cada 3 gens
            base_mut_rate = 0.10
            base_mut_strength = 0.25
            pulse_enabled = False  # Desabilitar pulse
        else:
            # FASE 3: Refinamento - ES domina, mutação mínima
            es_frequency = 2  # ES a cada 2 gens (50% do tempo)
            base_mut_rate = 0.05
            base_mut_strength = 0.15
            pulse_enabled = False
        
        use_openai_es = (self.gen % es_frequency == 0)
        current_mut_rate = base_mut_rate
        current_mut_strength = base_mut_strength
        
        # PULSE SHOCK: Só nas fases iniciais
        if pulse_enabled and not use_openai_es and self.gens_sem_melhoria >= 15:
            current_mut_rate = min(0.5, base_mut_rate * 3)
            current_mut_strength = min(0.6, base_mut_strength * 2)
            self.gens_sem_melhoria = 0
            print(" ⚡", end="")
        
        # HYBRID EVOLUTION
        if use_openai_es:
            # OpenAI ES: Evolução DIRECIONADA
            # Sigma diminui conforme avança (mais preciso)
            sigma = 0.20 if self.gen <= 50 else (0.12 if self.gen <= 150 else 0.08)
            lr = 0.03 if self.gen <= 50 else (0.05 if self.gen <= 150 else 0.07)
            
            self.brain.apply_openai_es(scores, learning_rate=lr, sigma=sigma)
            print(" 🎯", end="")
        else:
            # Elitismo: Com mutação adaptativa
            self.brain.apply_elitism_crossover(
                scores, 
                mutation_rate=current_mut_rate,
                mutation_strength=current_mut_strength,
                inject_random=0  # Sem injeção aleatória
            )
        
        return best_score, avg_score
    
    def demo(self, speed=0.15):
        """Demo visual usando a primeira rede."""
        from gpu_trainer import MegaBrain, VectorEnv
        
        # Carregar melhor rede
        path = self.save_dir / f"turbo_level{self.grid_size}.pt"
        if path.exists():
            brain = MegaBrain.load(path)
        else:
            print("  Sem rede salva para demo")
            return
        
        env = VectorEnv(self.grid_size, 1)
        state = env.reset()
        
        actions_names = ['⬆️ UP', '⬇️ DOWN', '⬅️ LEFT', '➡️ RIGHT']
        
        clear_screen()
        print(f"\n{'='*50}")
        print(f"  🎮 ULTRA LEVEL {self.grid_size}x{self.grid_size}")
        print(f"{'='*50}")
        
        for _ in range(self.max_steps):
            logits = brain.forward(state)
            action = logits.argmax(dim=1)
            
            clear_screen()
            print(f"\n{'='*50}")
            print(f"  🎮 ULTRA LEVEL {self.grid_size}x{self.grid_size}")
            print(f"{'='*50}")
            print(f"\n  Ação: {actions_names[action.item()]}")
            
            state = env.step(action)
            
            # Render simples
            pos = env.pos[0].cpu().numpy()
            visited = env.visited[0].cpu().numpy()
            print(f"\n  Passo: {env.steps[0].item()} | Células: {env.cells[0].item()}/{self.total_cells}")
            
            if env.dead[0]:
                print(f"\n  💀 MORREU!")
                break
            if env.done[0]:
                print(f"\n  🏆 PERFEITO!")
                break
            
            time.sleep(speed)
    
    def run(self, generations=300):
        """Executa treinamento Universal Explorer v2."""
        print(f"\n{'='*60}")
        print(f"  ☄️ UNIVERSAL EXPLORER v2 - Phase: {self.phase.upper()}")
        print(f"{'='*60}")
        print(f"  Grid Range: {self.min_grid}x{self.min_grid} to {self.max_grid}x{self.max_grid}")
        print(f"  Current Level: {self.current_level}x{self.current_level}")
        print(f"  Redes paralelas: {self.n_networks}")
        print(f"  Agentes por rede: {self.n_agents:,}")
        print(f"  Total agentes: {self.n_networks * self.n_agents:,}")
        print(f"  Max Steps: {self.max_steps}")
        print(f"\n{'-'*60}")
        
        for g in range(generations):
            t0 = time.time()
            best, avg = self.train_generation()
            dt = time.time() - t0
            
            total = self.n_networks * self.n_agents * self.max_steps
            speed = total / dt
            
            # Barra de progresso baseada no nível atual
            max_possible = self.current_level * self.current_level * 10 + 500
            progress = min(1, self.best_score / max_possible)
            bar = "█" * int(20 * progress) + "░" * (20 - int(20 * progress))
            
            print(
                f"  Gen {self.gen:4d} │ "
                f"Best: {best:5.0f} │ "
                f"Avg: {avg:5.0f} │ "
                f"Record: {self.best_score:5.0f} │ "
                f"Lvl: {self.current_level} │ "
                f"{speed/1e6:.0f}M/s │ "
                f"[{bar}]"
            )
            
            # BACKUP a cada 50 gerações
            if self.gen % 50 == 0:
                backup_path = self.save_dir / f"universal_gen{self.gen}.pt"
                self.brain.save_best(backup_path, 0)
                print(f"  💾 Backup: {backup_path.name}")
            
            # Avançar de nível se atingir threshold
            # IMPORTANTE: Requer CONSISTÊNCIA (Best E Avg altos)
            # Isso previne que uma mutação sortuda domine
            coverage_threshold = self.current_level * self.current_level * 10 + 200  # Reduzido para permitir avanço
            avg_threshold = coverage_threshold * 0.5  # Avg deve ser pelo menos 50% do threshold
            
            if (self.best_score >= coverage_threshold and 
                avg >= avg_threshold and 
                self.current_level < self.max_grid):
                print(f"\n  🎉 NÍVEL {self.current_level}x{self.current_level} DOMINADO!")
                print(f"  ✓ Best: {self.best_score:.0f} >= {coverage_threshold}")
                print(f"  ✓ Avg: {avg:.0f} >= {avg_threshold:.0f}")
                
                # Salvar checkpoint do nível
                level_save = self.save_dir / f"universal_{self.current_level}x{self.current_level}_master.pt"
                self.brain.save_best(level_save, 0)
                self.level_records[self.current_level] = self.best_score
                
                # Avançar
                self.current_level += 1
                self.best_score = 0  # Reset para novo nível
                self.gens_sem_melhoria = 0
                print(f"  ➡️ Avançando para {self.current_level}x{self.current_level}\n")
            
            # Checar se atingiu o máximo (10x10 dominado)
            if self.current_level > self.max_grid:
                print(f"\n  🏆 UNIVERSAL EXPLORER COMPLETO!")
                break


if __name__ == "__main__":
    trainer = UltraTrainer(
        min_grid=3,        # Start from 3x3
        max_grid=10,       # Target: 10x10
        n_networks=100,
        n_agents=2000,
        hidden=256,
        max_steps=200      # Sem limite rígido
    )
    trainer.run(1000)  # Treinar por muito tempo
