"""
IA Exploradora com Visualização em Tempo Real (Pygame).
Mostra os agentes aprendendo ao vivo!
"""

import numpy as np
import pygame
import time
from multiprocessing import Pool, cpu_count
import os

# Configurações visuais
CELL_SIZE = 80
GRID_SIZE = 3
WINDOW_SIZE = CELL_SIZE * GRID_SIZE + 400  # Extra para stats
FPS = 60

# Cores
COLORS = {
    'bg': (20, 20, 30),
    'unvisited': (40, 50, 70),
    'visited': (50, 180, 100),
    'agent': (255, 80, 80),
    'text': (255, 255, 255),
    'grid': (60, 70, 90),
}


class Brain:
    """Rede neural simples."""
    
    def __init__(self, hidden=64):
        scale = 0.5
        self.w1 = np.random.randn(11, hidden).astype(np.float32) * scale
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.w2 = np.random.randn(hidden, hidden).astype(np.float32) * scale
        self.b2 = np.zeros(hidden, dtype=np.float32)
        self.w3 = np.random.randn(hidden, 4).astype(np.float32) * scale
        self.b3 = np.zeros(4, dtype=np.float32)
    
    def forward(self, x):
        h1 = np.maximum(0, x @ self.w1 + self.b1)
        h2 = np.maximum(0, h1 @ self.w2 + self.b2)
        return h2 @ self.w3 + self.b3
    
    def get_params(self):
        return np.concatenate([self.w1.ravel(), self.b1, self.w2.ravel(), self.b2, self.w3.ravel(), self.b3])
    
    def set_params(self, p):
        i = 0
        s = 11*64; self.w1 = p[i:i+s].reshape(11,64); i += s
        s = 64; self.b1 = p[i:i+s]; i += s
        s = 64*64; self.w2 = p[i:i+s].reshape(64,64); i += s
        s = 64; self.b2 = p[i:i+s]; i += s
        s = 64*4; self.w3 = p[i:i+s].reshape(64,4); i += s
        self.b3 = p[i:]
    
    def copy(self):
        new = Brain()
        new.w1, new.b1 = self.w1.copy(), self.b1.copy()
        new.w2, new.b2 = self.w2.copy(), self.b2.copy()
        new.w3, new.b3 = self.w3.copy(), self.b3.copy()
        return new
    
    def mutate(self, rate=0.1, strength=0.3):
        p = self.get_params()
        mask = np.random.random(len(p)) < rate
        p += np.random.randn(len(p)).astype(np.float32) * strength * mask
        self.set_params(p)


class Env:
    """Ambiente 3x3."""
    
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
        return self._state()
    
    def _state(self):
        return np.hstack([self.pos.astype(np.float32) / 2, self.visited])
    
    def step(self, actions):
        moves = np.array([[-1,0], [1,0], [0,-1], [0,1]])
        active = ~self.done
        self.steps[active] += 1
        self.pos = np.clip(self.pos + moves[actions], 0, 2)
        
        idx = self.pos[:, 0] * 3 + self.pos[:, 1]
        was = self.visited[np.arange(self.n), idx]
        new = (was == 0) & active
        self.visited[np.arange(self.n), idx] = 1.0
        self.cells += new
        self.done = self.cells >= 9
        
        return self._state()


def eval_brain(args):
    """Avalia um cérebro (para multiprocessing)."""
    params, max_steps = args
    
    brain = Brain()
    brain.set_params(params)
    
    env = Env(1)
    state = env.reset()
    
    for _ in range(max_steps):
        logits = brain.forward(state)
        action = np.argmax(logits[0])
        state = env.step(np.array([action]))
        if env.done[0]:
            break
    
    useful = env.cells[0] - 1
    wasted = env.steps[0] - useful
    
    if env.done[0]:
        return 1000 - wasted * 100
    return env.cells[0] * 50 - wasted * 10


class VisualEvolution:
    """Evolução com visualização."""
    
    def __init__(self, pop_size=1000, max_steps=30):
        self.pop_size = pop_size
        self.max_steps = max_steps
        self.brain = Brain()
        self.best_brain = None
        self.best_score = -9999
        self.gen = 0
        self.history = []
        
        # Pygame
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_SIZE, CELL_SIZE * GRID_SIZE + 100))
        pygame.display.set_caption("🧬 IA Exploradora - Evolução ao Vivo")
        self.font = pygame.font.Font(None, 36)
        self.small_font = pygame.font.Font(None, 24)
        self.clock = pygame.time.Clock()
        
        # Pool de processos
        self.num_workers = max(1, cpu_count() - 1)
    
    def draw_grid(self, pos, visited, x_offset=0, y_offset=0, size=CELL_SIZE):
        """Desenha um grid."""
        for i in range(3):
            for j in range(3):
                x = x_offset + j * size
                y = y_offset + i * size
                
                # Cor da célula
                if visited[i * 3 + j]:
                    color = COLORS['visited']
                else:
                    color = COLORS['unvisited']
                
                pygame.draw.rect(self.screen, color, (x+2, y+2, size-4, size-4), border_radius=8)
                pygame.draw.rect(self.screen, COLORS['grid'], (x+2, y+2, size-4, size-4), 2, border_radius=8)
        
        # Agente
        ax = x_offset + pos[1] * size + size // 2
        ay = y_offset + pos[0] * size + size // 2
        pygame.draw.circle(self.screen, COLORS['agent'], (ax, ay), size // 3)
        pygame.draw.circle(self.screen, (255, 255, 255), (ax, ay), size // 3, 2)
    
    def draw_stats(self):
        """Desenha estatísticas."""
        x = CELL_SIZE * 3 + 20
        y = 20
        
        texts = [
            f"Geração: {self.gen}",
            f"Record: {self.best_score:.0f} pts",
            f"População: {self.pop_size}",
            f"",
            f"Sistema de Pontos:",
            f"  Completou: 1000 - desperdício×100",
            f"  Não completou: células×50 - desperdício×10",
            f"",
            f"Meta: 1000 pts (8 passos perfeitos)",
        ]
        
        for text in texts:
            surf = self.small_font.render(text, True, COLORS['text'])
            self.screen.blit(surf, (x, y))
            y += 25
    
    def run_demo_step(self, env, brain):
        """Executa um passo da demonstração."""
        state = env._state()
        logits = brain.forward(state)
        action = np.argmax(logits[0])
        env.step(np.array([action]))
        return action
    
    def train_step(self):
        """Executa uma geração de treinamento."""
        self.gen += 1
        
        # Criar mutações
        base_params = self.brain.get_params()
        mutations = []
        
        for i in range(self.pop_size):
            brain = self.brain.copy()
            if i > 0:  # Manter uma cópia exata
                brain.mutate(0.15, 0.5)
            mutations.append((brain.get_params(), self.max_steps))
        
        # Avaliar em paralelo
        with Pool(self.num_workers) as pool:
            scores = pool.map(eval_brain, mutations)
        
        scores = np.array(scores)
        best_idx = np.argmax(scores)
        best_score = scores[best_idx]
        
        # Atualizar melhor
        if best_score > self.best_score:
            self.best_score = best_score
            self.best_brain = Brain()
            self.best_brain.set_params(mutations[best_idx][0])
            self.brain = self.best_brain.copy()
        
        self.history.append(best_score)
        return best_score, np.mean(scores)
    
    def run(self):
        """Loop principal."""
        running = True
        demo_env = Env(1)
        demo_env.reset()
        demo_timer = 0
        demo_brain = self.brain.copy()
        
        train_gen = 0
        
        while running:
            # Eventos
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE:
                        # Treinar uma geração
                        best, avg = self.train_step()
                        print(f"Gen {self.gen} | Best: {best:.0f} | Avg: {avg:.0f} | Record: {self.best_score:.0f}")
                        demo_brain = self.brain.copy() if self.best_brain is None else self.best_brain.copy()
                        demo_env.reset()
            
            # Limpar tela
            self.screen.fill(COLORS['bg'])
            
            # Atualizar demo
            demo_timer += 1
            if demo_timer > 15:  # A cada 15 frames
                demo_timer = 0
                if not demo_env.done[0]:
                    self.run_demo_step(demo_env, demo_brain)
                else:
                    demo_env.reset()
            
            # Desenhar grid de demonstração
            self.draw_grid(demo_env.pos[0], demo_env.visited[0], 10, 10)
            
            # Info do demo
            info = f"Passo: {demo_env.steps[0]} | Células: {demo_env.cells[0]}/9"
            surf = self.font.render(info, True, COLORS['text'])
            self.screen.blit(surf, (10, CELL_SIZE * 3 + 20))
            
            # Estatísticas
            self.draw_stats()
            
            # Instrução
            inst = "ESPAÇO = Treinar 1 geração | ESC = Sair"
            surf = self.small_font.render(inst, True, (150, 150, 150))
            self.screen.blit(surf, (10, CELL_SIZE * 3 + 60))
            
            pygame.display.flip()
            self.clock.tick(FPS)
        
        pygame.quit()


def main():
    print("🎮 Visualização da IA Exploradora")
    print("   ESPAÇO = Treinar uma geração")
    print("   ESC = Sair")
    
    vis = VisualEvolution(pop_size=500, max_steps=30)
    vis.run()


if __name__ == "__main__":
    main()
