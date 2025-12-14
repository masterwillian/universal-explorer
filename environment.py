"""
Ambiente 3x3 para a IA exploradora.
O objetivo é visitar todos os 9 blocos no menor número de passos.
"""

import numpy as np


class GridWorld:
    """
    Ambiente de exploração 3x3.
    
    O agente começa em uma posição aleatória e deve visitar 
    todos os 9 blocos no menor número de passos possível.
    
    Ações:
        0: Cima
        1: Baixo
        2: Esquerda
        3: Direita
    """
    
    def __init__(self):
        self.grid_size = 3
        self.total_cells = self.grid_size * self.grid_size  # 9 blocos
        self.reset()
    
    def reset(self):
        """Reinicia o ambiente para um novo episódio."""
        # Posição inicial aleatória
        self.position = np.array([
            np.random.randint(0, self.grid_size),
            np.random.randint(0, self.grid_size)
        ])
        
        # Matriz de células visitadas (0 = não visitado, 1 = visitado)
        self.visited = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        self.visited[self.position[0], self.position[1]] = 1.0
        
        # Contador de passos
        self.steps = 0
        self.cells_visited = 1
        
        return self._get_state()
    
    def _get_state(self):
        """
        Retorna o estado atual como vetor.
        
        Estado contém:
        - Posição normalizada (2 valores)
        - Células visitadas (9 valores)
        Total: 11 valores
        """
        pos_normalized = self.position / (self.grid_size - 1)
        state = np.concatenate([
            pos_normalized.astype(np.float32),
            self.visited.flatten()
        ])
        return state
    
    def step(self, action):
        """
        Executa uma ação no ambiente.
        
        Args:
            action: 0=cima, 1=baixo, 2=esquerda, 3=direita
            
        Returns:
            state: Novo estado
            done: Se o episódio terminou
            info: Informações extras (passos, células visitadas)
        """
        self.steps += 1
        
        # Movimentos: [linha, coluna]
        moves = {
            0: np.array([-1, 0]),  # Cima
            1: np.array([1, 0]),   # Baixo
            2: np.array([0, -1]),  # Esquerda
            3: np.array([0, 1])    # Direita
        }
        
        # Calcular nova posição
        new_position = self.position + moves[action]
        
        # Verificar limites (se bater na parede, fica no lugar)
        new_position = np.clip(new_position, 0, self.grid_size - 1)
        
        self.position = new_position
        
        # Verificar se visitou nova célula
        if self.visited[self.position[0], self.position[1]] == 0:
            self.visited[self.position[0], self.position[1]] = 1.0
            self.cells_visited += 1
        
        # Episódio termina quando visitou todos os 9 blocos
        done = self.cells_visited >= self.total_cells
        
        info = {
            'steps': self.steps,
            'cells_visited': self.cells_visited,
            'success': done
        }
        
        return self._get_state(), done, info
    
    def render(self):
        """Renderiza o ambiente no console."""
        symbols = []
        for i in range(self.grid_size):
            row = []
            for j in range(self.grid_size):
                if np.array_equal(self.position, [i, j]):
                    row.append('🤖')
                elif self.visited[i, j]:
                    row.append('✅')
                else:
                    row.append('⬜')
            symbols.append(' '.join(row))
        
        print(f"\nPasso: {self.steps} | Visitados: {self.cells_visited}/9")
        print('\n'.join(symbols))
        print()


class VectorizedGridWorld:
    """
    Versão vetorizada do ambiente para treinar múltiplos agentes em paralelo.
    """
    
    def __init__(self, num_envs):
        self.num_envs = num_envs
        self.grid_size = 3
        self.total_cells = 9
        self.reset()
    
    def reset(self):
        """Reinicia todos os ambientes."""
        # Posições iniciais aleatórias para todos os agentes
        self.positions = np.random.randint(0, self.grid_size, size=(self.num_envs, 2))
        
        # Matrizes de células visitadas
        self.visited = np.zeros((self.num_envs, self.grid_size, self.grid_size), dtype=np.float32)
        
        # Marcar posições iniciais como visitadas
        for i in range(self.num_envs):
            self.visited[i, self.positions[i, 0], self.positions[i, 1]] = 1.0
        
        self.steps = np.zeros(self.num_envs, dtype=np.int32)
        self.cells_visited = np.ones(self.num_envs, dtype=np.int32)
        self.done = np.zeros(self.num_envs, dtype=bool)
        
        return self._get_states()
    
    def _get_states(self):
        """Retorna estados de todos os ambientes."""
        pos_normalized = self.positions / (self.grid_size - 1)
        states = np.concatenate([
            pos_normalized.astype(np.float32),
            self.visited.reshape(self.num_envs, -1)
        ], axis=1)
        return states
    
    def step(self, actions):
        """
        Executa ações em todos os ambientes.
        
        Args:
            actions: Array de ações para cada ambiente
            
        Returns:
            states: Novos estados
            dones: Array de flags de término
            infos: Lista de informações
        """
        # Não processar ambientes já finalizados
        active = ~self.done
        
        self.steps[active] += 1
        
        # Movimentos
        moves = np.array([
            [-1, 0],  # Cima
            [1, 0],   # Baixo
            [0, -1],  # Esquerda
            [0, 1]    # Direita
        ])
        
        # Aplicar movimentos
        action_moves = moves[actions]
        new_positions = self.positions + action_moves
        
        # Clip para limites
        new_positions = np.clip(new_positions, 0, self.grid_size - 1)
        
        # Atualizar posições apenas dos ativos
        self.positions[active] = new_positions[active]
        
        # Atualizar células visitadas
        for i in range(self.num_envs):
            if active[i]:
                r, c = self.positions[i]
                if self.visited[i, r, c] == 0:
                    self.visited[i, r, c] = 1.0
                    self.cells_visited[i] += 1
        
        # Verificar término
        self.done = self.cells_visited >= self.total_cells
        
        infos = {
            'steps': self.steps.copy(),
            'cells_visited': self.cells_visited.copy(),
            'success': self.done.copy()
        }
        
        return self._get_states(), self.done.copy(), infos
