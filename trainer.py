"""
IA Exploradora HARDCORE - Passo errado = MORTE.
Usa multiprocessing para máxima velocidade.
"""

import numpy as np
import time
import os
import multiprocessing as mp
from multiprocessing import Pool, cpu_count

# Necessário para Windows não abrir janelas extras
if __name__ != "__main__":
    mp.freeze_support()


def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')


class Brain:
    """Rede neural otimizada."""
    
    def __init__(self):
        s = 0.5
        self.w1 = np.random.randn(11, 64).astype(np.float32) * s
        self.b1 = np.zeros(64, dtype=np.float32)
        self.w2 = np.random.randn(64, 64).astype(np.float32) * s
        self.b2 = np.zeros(64, dtype=np.float32)
        self.w3 = np.random.randn(64, 4).astype(np.float32) * s
        self.b3 = np.zeros(4, dtype=np.float32)
    
    def forward(self, x):
        h1 = np.maximum(0, x @ self.w1 + self.b1)
        h2 = np.maximum(0, h1 @ self.w2 + self.b2)
        return h2 @ self.w3 + self.b3
    
    def get_params(self):
        return np.concatenate([self.w1.ravel(), self.b1, self.w2.ravel(), self.b2, self.w3.ravel(), self.b3])
    
    def set_params(self, p):
        i = 0
        self.w1 = p[i:i+11*64].reshape(11,64); i += 11*64
        self.b1 = p[i:i+64]; i += 64
        self.w2 = p[i:i+64*64].reshape(64,64); i += 64*64
        self.b2 = p[i:i+64]; i += 64
        self.w3 = p[i:i+64*4].reshape(64,4); i += 64*4
        self.b3 = p[i:]
    
    def copy(self):
        new = Brain()
        new.w1, new.b1 = self.w1.copy(), self.b1.copy()
        new.w2, new.b2 = self.w2.copy(), self.b2.copy()
        new.w3, new.b3 = self.w3.copy(), self.b3.copy()
        return new
    
    def mutate(self, rate=0.15, strength=0.5):
        p = self.get_params()
        mask = np.random.random(len(p)) < rate
        p += np.random.randn(len(p)).astype(np.float32) * strength * mask
        self.set_params(p)


class Env:
    """Ambiente 3x3 HARDCORE - passo errado = morte."""
    
    def __init__(self, n=1):
        self.n = n
        self.reset()
    
    def reset(self):
        self.pos = np.random.randint(0, 3, (self.n, 2))
        self.visited = np.zeros((self.n, 9), dtype=np.float32)
        idx = self.pos[:, 0] * 3 + self.pos[:, 1]
        self.visited[np.arange(self.n), idx] = 1.0
        self.steps = np.zeros(self.n, dtype=np.int32)
        self.cells = np.ones(self.n, dtype=np.int32)
        self.done = np.zeros(self.n, dtype=bool)
        self.dead = np.zeros(self.n, dtype=bool)  # Morreu por erro
        return self._state()
    
    def _state(self):
        return np.hstack([self.pos.astype(np.float32) / 2, self.visited])
    
    def step(self, actions):
        moves = np.array([[-1,0], [1,0], [0,-1], [0,1]])
        active = ~self.done & ~self.dead
        
        # Guardar posição antiga
        old_pos = self.pos.copy()
        
        # Calcular nova posição (sem clip ainda)
        new_pos = self.pos + moves[actions]
        
        # Verificar quem bateu na parede
        hit_wall = (
            (new_pos[:, 0] < 0) | (new_pos[:, 0] > 2) |
            (new_pos[:, 1] < 0) | (new_pos[:, 1] > 2)
        ) & active
        
        # Aplicar posição (com clip)
        self.pos = np.clip(new_pos, 0, 2)
        
        # Verificar quem pisou em célula já visitada
        idx = self.pos[:, 0] * 3 + self.pos[:, 1]
        was_visited = self.visited[np.arange(self.n), idx]
        stepped_on_visited = (was_visited == 1.0) & active & ~hit_wall
        
        # MATAR quem errou (bateu parede OU pisou em visitada)
        self.dead = self.dead | hit_wall | stepped_on_visited
        
        # Atualizar apenas quem está vivo e não errou
        alive_and_moved = active & ~self.dead
        self.steps[active] += 1  # Conta o passo mesmo se morreu
        
        # Marcar célula como visitada (só para quem sobreviveu)
        self.visited[np.arange(self.n), idx] = 1.0
        self.cells[alive_and_moved] += 1
        
        # Completou = visitou todas as 9 células
        self.done = (self.cells >= 9) & ~self.dead
        
        return self._state()


def eval_batch(args):
    """Avalia um batch de cérebros - MODO HARDCORE."""
    params_list, max_steps = args
    scores = []
    
    for params in params_list:
        brain = Brain()
        brain.set_params(params)
        
        total_score = 0
        
        # Testar em TODAS as 9 posições iniciais
        for start_row in range(3):
            for start_col in range(3):
                env = Env(1)
                env.reset()
                # Forçar posição inicial
                env.pos[0] = [start_row, start_col]
                env.visited = np.zeros((1, 9), dtype=np.float32)
                idx = start_row * 3 + start_col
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
                    
                    # Morreu ou completou = fim
                    if env.done[0] or env.dead[0]:
                        break
                
                # PONTUAÇÃO HARDCORE:
                if env.dead[0]:
                    # Morreu = pontuação baseada em quantas células visitou antes de morrer
                    total_score += env.cells[0] * 10  # Máximo 80 pts se morrer na 9ª
                elif env.done[0]:
                    # Completou! Pontuação perfeita = 1000 (8 passos exatos)
                    # Cada passo extra = -50 pts
                    extra_steps = env.steps[0] - 8
                    total_score += 1000 - extra_steps * 50
                else:
                    # Não morreu mas não completou (timeout)
                    total_score += env.cells[0] * 10 - 50
        
        # Média das 9 posições
        scores.append(total_score / 9)
    
    return scores


def render_grid(pos, visited, steps, cells):
    """Renderiza grid no terminal."""
    print(f"\n  Passo: {steps} | Células: {cells}/9")
    print("  ┌───┬───┬───┐")
    
    for i in range(3):
        row = "  │"
        for j in range(3):
            idx = i * 3 + j
            if pos[0] == i and pos[1] == j:
                row += " 🤖│"
            elif visited[idx]:
                row += " ✅│"
            else:
                row += " ⬜│"
        print(row)
        if i < 2:
            print("  ├───┼───┼───┤")
    
    print("  └───┴───┴───┘")


class Trainer:
    """Treinador com visualização."""
    
    def __init__(self, pop_size=1000, max_steps=30):
        self.pop_size = pop_size
        self.max_steps = max_steps
        self.brain = Brain()
        self.best_brain = None
        self.best_score = -9999
        self.gen = 0
        self.num_workers = max(1, cpu_count())
        
        print(f"🧠 Usando {self.num_workers} CPUs para treinamento paralelo")
    
    def train_generation(self):
        """Treina uma geração."""
        self.gen += 1
        
        # Criar mutações
        mutations = []
        for i in range(self.pop_size):
            brain = self.brain.copy()
            if i > 0:
                brain.mutate(0.15, 0.5)
            mutations.append(brain.get_params())
        
        # Dividir em batches para cada worker
        batch_size = self.pop_size // self.num_workers
        batches = []
        for i in range(0, self.pop_size, batch_size):
            batch = mutations[i:i+batch_size]
            batches.append((batch, self.max_steps))
        
        # Avaliar em paralelo
        with Pool(self.num_workers) as pool:
            results = pool.map(eval_batch, batches)
        
        # Juntar resultados
        scores = []
        for r in results:
            scores.extend(r)
        scores = np.array(scores)
        
        # Melhor
        best_idx = np.argmax(scores)
        best_score = scores[best_idx]
        avg = np.mean(scores)
        
        # Atualizar
        if best_score > self.best_score:
            self.best_score = best_score
            self.best_brain = Brain()
            self.best_brain.set_params(mutations[best_idx])
            self.brain = self.best_brain.copy()
        
        return best_score, avg
    
    def demo(self, brain=None, speed=0.3):
        """Demonstra um agente."""
        if brain is None:
            brain = self.best_brain if self.best_brain else self.brain
        
        env = Env(1)
        state = env.reset()
        actions = ['⬆️ CIMA', '⬇️ BAIXO', '⬅️ ESQ', '➡️ DIR']
        
        clear_screen()
        print("\n" + "="*40)
        print("     🎬 MODO HARDCORE - ERRO = MORTE")
        print("="*40)
        render_grid(env.pos[0], env.visited[0], env.steps[0], env.cells[0])
        time.sleep(speed)
        
        for _ in range(20):
            logits = brain.forward(state)
            action = np.argmax(logits[0])
            
            clear_screen()
            print("\n" + "="*40)
            print("     🎬 MODO HARDCORE - ERRO = MORTE")
            print("="*40)
            print(f"\n  Ação: {actions[action]}")
            
            state = env.step(np.array([action]))
            render_grid(env.pos[0], env.visited[0], env.steps[0], env.cells[0])
            
            if env.dead[0]:
                print(f"\n  💀 MORREU! (passo errado após {env.cells[0]} células)")
                break
            
            if env.done[0]:
                print(f"\n  🏆 PERFEITO! Completou em {env.steps[0]} passos!")
                break
            
            time.sleep(speed)
        
        return env.steps[0], env.cells[0]
    
    def run(self, generations=100, show_demo_every=10):
        """Executa o treinamento com visualização."""
        print("\n" + "="*60)
        print("     💀 MODO HARDCORE - PASSO ERRADO = MORTE")
        print("="*60)
        print(f"\n  População: {self.pop_size} agentes")
        print(f"  Máx passos: {self.max_steps}")
        print(f"  Workers: {self.num_workers} CPUs")
        print(f"\n  ⚠️ REGRAS HARDCORE:")
        print(f"    - Pisar em célula já visitada = MORTE")
        print(f"    - Bater na parede = MORTE")
        print(f"    - Objetivo: 9 células em 8 passos PERFEITOS")
        print(f"\n  Pontuação:")
        print(f"    Completou: 1000 - (passos extras × 50)")
        print(f"    Morreu: células × 10")
        print("\n" + "-"*60)
        
        start = time.time()
        
        for g in range(generations):
            t0 = time.time()
            best, avg = self.train_generation()
            dt = time.time() - t0
            
            speed = (self.pop_size * self.max_steps) / dt
            
            # Mostrar progresso
            bar_len = 20
            progress = min(1.0, max(0, self.best_score) / 1000)
            filled = int(bar_len * progress)
            bar = "█" * filled + "░" * (bar_len - filled)
            
            print(
                f"  Gen {self.gen:4d} │ "
                f"Melhor: {best:6.0f} │ "
                f"Média: {avg:6.0f} │ "
                f"Record: {self.best_score:6.0f} │ "
                f"{speed:,.0f} steps/s │ "
                f"[{bar}]"
            )
            
            # Demo a cada N gerações
            if self.gen % show_demo_every == 0 and self.best_brain:
                input("\n  ▶ Pressione ENTER para ver demonstração...")
                self.demo(speed=0.2)
                input("\n  ▶ Pressione ENTER para continuar treinamento...")
                print("\n" + "-"*60)
            
            # Objetivo
            if self.best_score >= 800:
                print(f"\n  🎉 OBJETIVO ALCANÇADO! {self.best_score:.0f} pontos!")
                break
        
        total = time.time() - start
        print(f"\n  ⏱️ Tempo total: {total:.1f}s")
        print(f"  🏆 Melhor pontuação: {self.best_score:.0f}")
        
        if self.best_brain:
            input("\n  ▶ Pressione ENTER para demonstração final...")
            self.demo(speed=0.4)


if __name__ == "__main__":
    mp.freeze_support()  # Necessário para Windows
    trainer = Trainer(pop_size=500, max_steps=30)
    trainer.run(generations=100, show_demo_every=20)
