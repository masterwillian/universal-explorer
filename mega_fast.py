"""
Versão MEGA-RÁPIDA do algoritmo evolutivo.
TODOS os agentes usam a MESMA rede neural mas com perturbações no estado.
Isso permite processamento em batch real.
"""

import numpy as np
import time
from pathlib import Path


class VectorBrain:
    """
    Rede neural que processa TODOS os agentes de uma vez.
    """
    
    def __init__(self, input_size=11, hidden_size=64, output_size=4):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        # Inicializar pesos
        scale = np.sqrt(2.0 / input_size)
        self.w1 = np.random.randn(input_size, hidden_size).astype(np.float32) * scale
        self.b1 = np.zeros(hidden_size, dtype=np.float32)
        
        scale = np.sqrt(2.0 / hidden_size)
        self.w2 = np.random.randn(hidden_size, hidden_size).astype(np.float32) * scale
        self.b2 = np.zeros(hidden_size, dtype=np.float32)
        
        self.w3 = np.random.randn(hidden_size, output_size).astype(np.float32) * scale
        self.b3 = np.zeros(output_size, dtype=np.float32)
    
    def forward(self, x):
        """
        Forward pass vetorizado para TODOS os agentes de uma vez.
        x: (num_agents, input_size)
        returns: (num_agents, output_size)
        """
        h1 = np.maximum(0, x @ self.w1 + self.b1)
        h2 = np.maximum(0, h1 @ self.w2 + self.b2)
        return h2 @ self.w3 + self.b3
    
    def get_flat_params(self):
        return np.concatenate([
            self.w1.ravel(), self.b1, 
            self.w2.ravel(), self.b2,
            self.w3.ravel(), self.b3
        ])
    
    def set_flat_params(self, params):
        idx = 0
        s = self.input_size * self.hidden_size
        self.w1 = params[idx:idx+s].reshape(self.input_size, self.hidden_size)
        idx += s
        self.b1 = params[idx:idx+self.hidden_size]
        idx += self.hidden_size
        s = self.hidden_size * self.hidden_size
        self.w2 = params[idx:idx+s].reshape(self.hidden_size, self.hidden_size)
        idx += s
        self.b2 = params[idx:idx+self.hidden_size]
        idx += self.hidden_size
        s = self.hidden_size * self.output_size
        self.w3 = params[idx:idx+s].reshape(self.hidden_size, self.output_size)
        idx += s
        self.b3 = params[idx:]
    
    def copy(self):
        new = VectorBrain(self.input_size, self.hidden_size, self.output_size)
        new.w1, new.b1 = self.w1.copy(), self.b1.copy()
        new.w2, new.b2 = self.w2.copy(), self.b2.copy()
        new.w3, new.b3 = self.w3.copy(), self.b3.copy()
        return new
    
    def mutate(self, rate=0.1, strength=0.3):
        params = self.get_flat_params()
        mask = np.random.random(len(params)) < rate
        params += np.random.randn(len(params)).astype(np.float32) * strength * mask
        self.set_flat_params(params)


class VectorEnv:
    """
    Ambiente 3x3 100% vetorizado.
    """
    
    def __init__(self, n):
        self.n = n
    
    def reset(self):
        # Posições (n, 2)
        self.pos = np.random.randint(0, 3, (self.n, 2))
        
        # Visited bitmap (n, 9)
        self.visited = np.zeros((self.n, 9), dtype=np.float32)
        idx = self.pos[:, 0] * 3 + self.pos[:, 1]
        self.visited[np.arange(self.n), idx] = 1.0
        
        self.steps = np.zeros(self.n, dtype=np.int32)
        self.cells = np.ones(self.n, dtype=np.int32)
        self.done = np.zeros(self.n, dtype=bool)
        
        return self._states()
    
    def _states(self):
        pos_norm = self.pos.astype(np.float32) / 2.0
        return np.hstack([pos_norm, self.visited])
    
    def step(self, actions):
        """Passo vetorizado."""
        active = ~self.done
        self.steps[active] += 1
        
        # Movimentos
        moves = np.array([[-1,0], [1,0], [0,-1], [0,1]])
        self.pos = np.clip(self.pos + moves[actions], 0, 2)
        
        # Atualizar visited
        idx = self.pos[:, 0] * 3 + self.pos[:, 1]
        was_visited = self.visited[np.arange(self.n), idx]
        new_visit = (was_visited == 0) & active
        self.visited[np.arange(self.n), idx] = 1.0
        self.cells += new_visit
        
        self.done = self.cells >= 9
        return self._states()


class MegaFastEvolution:
    """
    Evolução MEGA-RÁPIDA.
    
    Usa uma única rede para avaliar todos. A "população" são
    diferentes sementes de mutação aplicadas à rede base.
    """
    
    def __init__(self, pop_size=10000, max_steps=30):
        self.pop_size = pop_size
        self.max_steps = max_steps
        self.brain = VectorBrain()
        self.best_brain = None
        self.best_score = -999999
        self.gen = 0
    
    def evaluate(self):
        """
        Avalia TODA população com uma única rede.
        Cada agente executa em paralelo no mesmo episódio.
        """
        env = VectorEnv(self.pop_size)
        states = env.reset()
        
        for _ in range(self.max_steps):
            # Forward pass para TODOS de uma vez!
            logits = self.brain.forward(states)
            actions = np.argmax(logits, axis=1)
            states = env.step(actions)
            
            if np.all(env.done):
                break
        
        # Calcular scores
        useful = env.cells - 1
        wasted = env.steps - useful
        
        scores = np.where(
            env.done,
            1000 - wasted * 100,  # Completou
            env.cells * 50 - wasted * 10  # Não completou
        )
        
        return scores, env
    
    def run_generation(self, mut_rate=0.15, mut_strength=0.5):
        """
        Executa uma geração com strategy evolution.
        """
        self.gen += 1
        
        # Avaliar rede atual
        base_scores, _ = self.evaluate()
        best_base = np.max(base_scores)
        
        # Tentar mutações
        best_mutant_score = -999999
        best_mutant = None
        
        num_tries = 100  # Número de mutações a testar
        
        for _ in range(num_tries):
            # Criar mutação
            mutant = self.brain.copy()
            mutant.mutate(mut_rate, mut_strength)
            
            # Temporariamente usar mutante
            old_brain = self.brain
            self.brain = mutant
            
            scores, _ = self.evaluate()
            trial_best = np.max(scores)
            
            if trial_best > best_mutant_score:
                best_mutant_score = trial_best
                best_mutant = mutant.copy()
            
            self.brain = old_brain
        
        # Escolher melhor
        if best_mutant_score > best_base:
            self.brain = best_mutant
            if best_mutant_score > self.best_score:
                self.best_score = best_mutant_score
                self.best_brain = best_mutant.copy()
                print(f"🏆 Record: {self.best_score:.0f}")
        
        return max(best_base, best_mutant_score), np.mean(base_scores)
    
    def train(self, generations=100):
        print(f"\n🚀 MEGA-FAST: {self.pop_size} agentes")
        
        start = time.time()
        
        for g in range(generations):
            t0 = time.time()
            best, avg = self.run_generation()
            dt = time.time() - t0
            
            # Calcular velocidade: avaliações * max_steps
            evals = 101  # 1 base + 100 mutações
            speed = (self.pop_size * self.max_steps * evals) / dt
            
            print(f"Gen {self.gen:3d} | Best: {best:6.0f} | Avg: {avg:6.0f} | Record: {self.best_score:6.0f} | {speed:,.0f} steps/s")
            
            if self.best_score >= 800:
                print(f"\n🎉 OBJETIVO!")
                break
        
        print(f"\nTempo: {time.time()-start:.1f}s")
    
    def demo(self):
        if self.best_brain is None:
            return
        
        print(f"\n🎬 Demo (Score: {self.best_score})")
        
        old = self.brain
        self.brain = self.best_brain
        
        env = VectorEnv(1)
        state = env.reset()
        
        names = ['⬆️', '⬇️', '⬅️', '➡️']
        
        for _ in range(20):
            self._render(env)
            logits = self.brain.forward(state)
            action = np.argmax(logits[0])
            print(f"Ação: {names[action]}")
            state = env.step(np.array([action]))
            
            if env.done[0]:
                self._render(env)
                print(f"✅ {env.steps[0]} passos!")
                break
        
        self.brain = old
    
    def _render(self, env):
        pos = env.pos[0]
        v = env.visited[0].reshape(3, 3)
        print(f"\nPasso {env.steps[0]} | {env.cells[0]}/9")
        for i in range(3):
            row = []
            for j in range(3):
                if i == pos[0] and j == pos[1]:
                    row.append('🤖')
                elif v[i,j]:
                    row.append('✅')
                else:
                    row.append('⬜')
            print(' '.join(row))


if __name__ == "__main__":
    engine = MegaFastEvolution(pop_size=10000, max_steps=30)
    engine.train(generations=200)
    engine.demo()
