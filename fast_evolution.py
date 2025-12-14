"""
Versão ULTRA-RÁPIDA do algoritmo evolutivo.
Usa processamento vetorizado em NumPy puro para máxima velocidade.

Em vez de ter N redes neurais separadas, usamos uma única rede
e representamos a população como perturbações nos pesos.
"""

import numpy as np
import torch
import time
from pathlib import Path


class FastBrain:
    """
    Rede neural otimizada usando NumPy puro.
    Muito mais rápida que PyTorch para redes pequenas.
    """
    
    def __init__(self, input_size=11, hidden_size=64, output_size=4):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        # Pesos como arrays NumPy (muito mais rápido para redes pequenas)
        scale = 0.1
        self.w1 = np.random.randn(input_size, hidden_size).astype(np.float32) * scale
        self.b1 = np.zeros(hidden_size, dtype=np.float32)
        self.w2 = np.random.randn(hidden_size, hidden_size).astype(np.float32) * scale
        self.b2 = np.zeros(hidden_size, dtype=np.float32)
        self.w3 = np.random.randn(hidden_size, output_size).astype(np.float32) * scale
        self.b3 = np.zeros(output_size, dtype=np.float32)
    
    def forward_batch(self, x):
        """
        Forward pass para batch de estados.
        x: shape (batch_size, input_size)
        returns: shape (batch_size, output_size)
        """
        # Camada 1
        h1 = np.maximum(0, x @ self.w1 + self.b1)  # ReLU
        # Camada 2  
        h2 = np.maximum(0, h1 @ self.w2 + self.b2)  # ReLU
        # Camada 3 (saída)
        out = h2 @ self.w3 + self.b3
        return out
    
    def get_actions_batch(self, states):
        """Retorna ações para batch de estados."""
        logits = self.forward_batch(states)
        return np.argmax(logits, axis=1).astype(np.int32)
    
    def get_flat_params(self):
        """Retorna todos os parâmetros como vetor 1D."""
        return np.concatenate([
            self.w1.flatten(), self.b1,
            self.w2.flatten(), self.b2,
            self.w3.flatten(), self.b3
        ])
    
    def set_flat_params(self, params):
        """Define parâmetros a partir de vetor 1D."""
        idx = 0
        
        size = self.input_size * self.hidden_size
        self.w1 = params[idx:idx+size].reshape(self.input_size, self.hidden_size)
        idx += size
        
        self.b1 = params[idx:idx+self.hidden_size]
        idx += self.hidden_size
        
        size = self.hidden_size * self.hidden_size
        self.w2 = params[idx:idx+size].reshape(self.hidden_size, self.hidden_size)
        idx += size
        
        self.b2 = params[idx:idx+self.hidden_size]
        idx += self.hidden_size
        
        size = self.hidden_size * self.output_size
        self.w3 = params[idx:idx+size].reshape(self.hidden_size, self.output_size)
        idx += size
        
        self.b3 = params[idx:idx+self.output_size]
    
    def num_params(self):
        """Número total de parâmetros."""
        return len(self.get_flat_params())
    
    def clone(self):
        """Cria cópia."""
        new = FastBrain(self.input_size, self.hidden_size, self.output_size)
        new.w1 = self.w1.copy()
        new.b1 = self.b1.copy()
        new.w2 = self.w2.copy()
        new.b2 = self.b2.copy()
        new.w3 = self.w3.copy()
        new.b3 = self.b3.copy()
        return new
    
    def mutate(self, rate=0.1, strength=0.3):
        """Aplica mutação."""
        params = self.get_flat_params()
        mask = np.random.random(len(params)) < rate
        noise = np.random.randn(len(params)).astype(np.float32) * strength
        params = params + noise * mask
        self.set_flat_params(params)
    
    def save(self, filepath):
        """Salva pesos."""
        np.savez(filepath, 
                 w1=self.w1, b1=self.b1,
                 w2=self.w2, b2=self.b2,
                 w3=self.w3, b3=self.b3,
                 sizes=[self.input_size, self.hidden_size, self.output_size])
    
    def load(self, filepath):
        """Carrega pesos."""
        data = np.load(filepath)
        self.w1 = data['w1']
        self.b1 = data['b1']
        self.w2 = data['w2']
        self.b2 = data['b2']
        self.w3 = data['w3']
        self.b3 = data['b3']


class FastGridWorld:
    """
    Ambiente 3x3 ULTRA-OTIMIZADO com NumPy vetorizado.
    Processa todos os agentes em paralelo.
    """
    
    def __init__(self, num_envs):
        self.num_envs = num_envs
        self.grid_size = 3
        self.total_cells = 9
    
    def reset(self):
        """Reinicia todos os ambientes."""
        # Posições: (num_envs, 2) - [row, col]
        self.positions = np.random.randint(0, self.grid_size, size=(self.num_envs, 2))
        
        # Visited: bitmap para cada agente (num_envs, 9)
        self.visited = np.zeros((self.num_envs, 9), dtype=np.float32)
        
        # Marcar posição inicial como visitada
        initial_cells = self.positions[:, 0] * 3 + self.positions[:, 1]
        self.visited[np.arange(self.num_envs), initial_cells] = 1.0
        
        self.steps = np.zeros(self.num_envs, dtype=np.int32)
        self.cells_visited = np.ones(self.num_envs, dtype=np.int32)
        self.done = np.zeros(self.num_envs, dtype=bool)
        
        return self._get_states()
    
    def _get_states(self):
        """Estados: posição normalizada (2) + visited (9) = 11 valores."""
        pos_norm = self.positions.astype(np.float32) / 2.0
        return np.concatenate([pos_norm, self.visited], axis=1)
    
    def step(self, actions):
        """
        Executa ações vetorizadas.
        actions: array (num_envs,) com valores 0-3
        """
        # Só processar não-finalizados
        active = ~self.done
        
        self.steps[active] += 1
        
        # Movimentos: 0=cima, 1=baixo, 2=esquerda, 3=direita
        # moves[action] = [delta_row, delta_col]
        moves = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]], dtype=np.int32)
        
        # Aplicar movimentos
        deltas = moves[actions]
        new_pos = self.positions + deltas
        
        # Clip para limites
        new_pos = np.clip(new_pos, 0, self.grid_size - 1)
        
        # Atualizar apenas ativos
        self.positions[active] = new_pos[active]
        
        # Calcular índice da célula atual (0-8)
        current_cells = self.positions[:, 0] * 3 + self.positions[:, 1]
        
        # Verificar células novas
        was_visited = self.visited[np.arange(self.num_envs), current_cells]
        new_visit = (was_visited == 0) & active
        
        # Marcar como visitada
        self.visited[np.arange(self.num_envs), current_cells] = 1.0
        self.cells_visited[new_visit] += 1
        
        # Verificar término
        self.done = self.cells_visited >= self.total_cells
        
        return self._get_states(), self.done.copy()


class FastEvolution:
    """
    Motor de evolução ULTRA-RÁPIDO.
    
    Usa uma única rede base e avalia multiplas cópias mutadas em paralelo.
    """
    
    def __init__(self, population_size=10000, max_steps=30):
        self.population_size = population_size
        self.max_steps = max_steps
        
        # Rede base
        self.base_brain = FastBrain(input_size=11, hidden_size=64, output_size=4)
        
        # Melhor encontrado
        self.best_brain = None
        self.best_score = -float('inf')
        self.generation = 0
        
        # Diretório para saves
        self.save_dir = Path("checkpoints")
        self.save_dir.mkdir(exist_ok=True)
    
    def evaluate_population(self, mutation_rate=0.1, mutation_strength=0.3):
        """
        Avalia toda população de uma vez.
        Cria mutações da rede base e avalia cada uma.
        """
        scores = np.zeros(self.population_size)
        base_params = self.base_brain.get_flat_params()
        num_params = len(base_params)
        
        # Processar em batches grandes
        batch_size = min(5000, self.population_size)
        
        for batch_start in range(0, self.population_size, batch_size):
            batch_end = min(batch_start + batch_size, self.population_size)
            current_batch = batch_end - batch_start
            
            # Criar ambiente vetorizado
            env = FastGridWorld(current_batch)
            states = env.reset()
            
            # Criar mutações para o batch
            brains = []
            for _ in range(current_batch):
                brain = self.base_brain.clone()
                brain.mutate(mutation_rate, mutation_strength)
                brains.append(brain)
            
            # Manter uma cópia exata no primeiro slot
            if batch_start == 0:
                brains[0] = self.base_brain.clone()
            
            # Simular episódios
            for step in range(self.max_steps):
                # Cada agente usa seu próprio cérebro
                actions = np.zeros(current_batch, dtype=np.int32)
                
                for i, brain in enumerate(brains):
                    if not env.done[i]:
                        logits = brain.forward_batch(states[i:i+1])
                        actions[i] = np.argmax(logits[0])
                
                states, dones = env.step(actions)
                
                if np.all(env.done):
                    break
            
            # Calcular scores
            for i in range(current_batch):
                cells = env.cells_visited[i]
                steps = env.steps[i]
                useful = cells - 1
                wasted = steps - useful
                
                if env.done[i]:
                    scores[batch_start + i] = 1000 - wasted * 100
                else:
                    scores[batch_start + i] = cells * 50 - wasted * 10
        
        return scores
    
    def run_generation(self, mutation_rate=0.1, mutation_strength=0.3):
        """Executa uma geração."""
        self.generation += 1
        
        scores = self.evaluate_population(mutation_rate, mutation_strength)
        
        best_idx = np.argmax(scores)
        best_score = scores[best_idx]
        avg_score = np.mean(scores)
        
        # Atualizar melhor
        if best_score > self.best_score:
            self.best_score = best_score
            # Recriar a mutação vencedora
            np.random.seed(best_idx)  # Reproduzir a mesma mutação
            self.best_brain = self.base_brain.clone()
            self.best_brain.mutate(mutation_rate, mutation_strength)
            self.base_brain = self.best_brain.clone()
            print(f"🏆 Nova melhor! Pontos: {best_score:.0f}")
        
        return best_score, avg_score
    
    def train(self, num_generations=100, verbose=True):
        """Treina a população."""
        print(f"\n🚀 Treinamento ULTRA-RÁPIDO com {self.population_size} agentes")
        print(f"📊 Meta: 1000 pontos (9 células em 8 passos)\n")
        
        start_time = time.time()
        steps_per_sec_total = 0
        
        for gen in range(num_generations):
            gen_start = time.time()
            
            best, avg = self.run_generation()
            
            gen_time = time.time() - gen_start
            steps_this_gen = self.population_size * self.max_steps
            steps_per_sec = steps_this_gen / gen_time
            steps_per_sec_total += steps_per_sec
            
            if verbose:
                print(
                    f"Gen {self.generation:4d} | "
                    f"Melhor: {best:6.0f} | "
                    f"Média: {avg:6.0f} | "
                    f"Record: {self.best_score:6.0f} | "
                    f"{steps_per_sec:,.0f} steps/s"
                )
            
            if self.best_score >= 800:
                print(f"\n🎉 OBJETIVO: {self.best_score:.0f} pontos!")
                break
        
        total_time = time.time() - start_time
        avg_speed = steps_per_sec_total / num_generations
        print(f"\n⏱️ Tempo: {total_time:.1f}s | Velocidade média: {avg_speed:,.0f} steps/s")
    
    def demo(self, num_episodes=3):
        """Demonstra o melhor agente."""
        if self.best_brain is None:
            print("❌ Nenhum agente treinado!")
            return
        
        print(f"\n🎬 Demo (Score: {self.best_score:.0f})\n")
        
        action_names = ['⬆️', '⬇️', '⬅️', '➡️']
        
        for ep in range(num_episodes):
            print(f"═══ Ep {ep+1} ═══")
            
            env = FastGridWorld(1)
            state = env.reset()
            
            self._render(env)
            
            for step in range(20):
                action = self.best_brain.get_actions_batch(state)[0]
                print(f"Ação: {action_names[action]}")
                
                state, done = env.step(np.array([action]))
                self._render(env)
                
                if done[0]:
                    print(f"✅ {env.steps[0]} passos!\n")
                    break
    
    def _render(self, env):
        """Renderiza ambiente."""
        pos = env.positions[0]
        visited = env.visited[0].reshape(3, 3)
        
        print(f"Passo: {env.steps[0]} | Visitados: {env.cells_visited[0]}/9")
        for i in range(3):
            row = []
            for j in range(3):
                if pos[0] == i and pos[1] == j:
                    row.append('🤖')
                elif visited[i, j]:
                    row.append('✅')
                else:
                    row.append('⬜')
            print(' '.join(row))
        print()


def main():
    """Teste rápido."""
    engine = FastEvolution(
        population_size=10000,
        max_steps=30
    )
    
    engine.train(num_generations=100)
    engine.demo(num_episodes=2)


if __name__ == "__main__":
    main()
