"""
Rede Neural do Agente usando PyTorch.
O cérebro da IA exploradora.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class ExplorerBrain(nn.Module):
    """
    Rede neural que decide as ações da IA exploradora.
    
    Entrada: Estado do ambiente (11 valores)
        - Posição normalizada (2)
        - Células visitadas (9)
    
    Saída: Probabilidades de cada ação (4 valores)
        - Cima, Baixo, Esquerda, Direita
    """
    
    def __init__(self, input_size=11, hidden_size=64, output_size=4):
        super(ExplorerBrain, self).__init__()
        
        # Rede mais profunda para aprender padrões espaciais
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, hidden_size)
        self.fc4 = nn.Linear(hidden_size, output_size)
        
        # Inicialização dos pesos
        self._init_weights()
    
    def _init_weights(self):
        """Inicializa os pesos com valores pequenos."""
        for layer in [self.fc1, self.fc2, self.fc3, self.fc4]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    
    def forward(self, x):
        """Forward pass da rede."""
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = self.fc4(x)
        return x
    
    def get_action(self, state, deterministic=False):
        """
        Escolhe uma ação baseada no estado.
        
        Args:
            state: Estado do ambiente (numpy array ou tensor)
            deterministic: Se True, escolhe a melhor ação. Se False, amostra.
            
        Returns:
            action: Ação escolhida (0-3)
        """
        if isinstance(state, np.ndarray):
            state = torch.FloatTensor(state)
        
        if state.dim() == 1:
            state = state.unsqueeze(0)
        
        with torch.no_grad():
            logits = self.forward(state)
            
            if deterministic:
                action = logits.argmax(dim=-1).item()
            else:
                probs = F.softmax(logits, dim=-1)
                action = torch.multinomial(probs, 1).item()
        
        return action
    
    def get_actions_batch(self, states, deterministic=False):
        """
        Escolhe ações para um batch de estados.
        
        Args:
            states: Batch de estados (numpy array ou tensor)
            deterministic: Se True, escolhe as melhores ações.
            
        Returns:
            actions: Array de ações
        """
        if isinstance(states, np.ndarray):
            states = torch.FloatTensor(states)
        
        with torch.no_grad():
            logits = self.forward(states)
            
            if deterministic:
                actions = logits.argmax(dim=-1).numpy()
            else:
                probs = F.softmax(logits, dim=-1)
                actions = torch.multinomial(probs, 1).squeeze(-1).numpy()
        
        return actions
    
    def mutate(self, mutation_rate=0.1, mutation_strength=0.3):
        """
        Aplica mutação nos pesos da rede (para algoritmo evolutivo).
        
        Args:
            mutation_rate: Probabilidade de cada peso sofrer mutação
            mutation_strength: Magnitude da mutação
        """
        with torch.no_grad():
            for param in self.parameters():
                # Máscara de quais pesos vão mutar
                mask = torch.rand_like(param) < mutation_rate
                # Ruído gaussiano
                noise = torch.randn_like(param) * mutation_strength
                # Aplicar mutação apenas onde a máscara é True
                param.add_(noise * mask.float())
    
    def copy_from(self, other):
        """Copia os pesos de outra rede."""
        self.load_state_dict(other.state_dict())
    
    def clone(self):
        """Cria uma cópia idêntica desta rede."""
        new_brain = ExplorerBrain(
            input_size=self.fc1.in_features,
            hidden_size=self.fc1.out_features,
            output_size=self.fc4.out_features
        )
        new_brain.copy_from(self)
        return new_brain


class Population:
    """
    Gerencia uma população de agentes para evolução.
    """
    
    def __init__(self, size=10000, input_size=11, hidden_size=32, output_size=4):
        self.size = size
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        # Criar população inicial
        self.agents = [
            ExplorerBrain(input_size, hidden_size, output_size)
            for _ in range(size)
        ]
        
        self.generation = 0
        self.best_agent = None
        self.best_score = 0  # MAIOR = MELHOR
    
    def evaluate_all(self, env_class, max_steps=100):
        """
        Avalia todos os agentes no ambiente.
        
        Args:
            env_class: Classe do ambiente a usar
            max_steps: Máximo de passos por episódio
            
        Returns:
            scores: Lista de scores (passos para completar)
        """
        scores = []
        
        for agent in self.agents:
            env = env_class()
            state = env.reset()
            
            total_steps = 0
            done = False
            
            while not done and total_steps < max_steps:
                action = agent.get_action(state, deterministic=True)
                state, done, info = env.step(action)
                total_steps += 1
            
            # Score: passos usados (penalidade se não completou)
            if done:
                score = total_steps
            else:
                score = max_steps + (9 - info['cells_visited']) * 10
            
            scores.append(score)
        
        return scores
    
    def evolve(self, scores, mutation_rate=0.1, mutation_strength=0.3):
        """
        Evolui a população baseado nos scores.
        
        Estratégia: Pegar o melhor agente, copiar para toda população,
        e aplicar mutações.
        
        Args:
            scores: Lista de scores de cada agente
            mutation_rate: Taxa de mutação
            mutation_strength: Força da mutação
        """
        self.generation += 1
        
        # Encontrar o melhor agente (menor score = melhor)
        best_idx = np.argmin(scores)
        current_best_score = scores[best_idx]
        
        # Atualizar melhor global se necessário
        if current_best_score < self.best_score:
            self.best_score = current_best_score
            self.best_agent = self.agents[best_idx].clone()
            print(f"🏆 Nova melhor IA encontrada! Score: {self.best_score}")
        
        # Usar o melhor agente desta geração como base
        champion = self.agents[best_idx]
        
        # Substituir toda população por cópias mutadas do campeão
        for i in range(self.size):
            self.agents[i].copy_from(champion)
            if i > 0:  # Manter um clone exato do campeão
                self.agents[i].mutate(mutation_rate, mutation_strength)
        
        return current_best_score
    
    def save_best(self, filepath):
        """Salva o melhor agente."""
        if self.best_agent is not None:
            torch.save({
                'state_dict': self.best_agent.state_dict(),
                'generation': self.generation,
                'score': self.best_score,
                'input_size': self.input_size,
                'hidden_size': self.hidden_size,
                'output_size': self.output_size
            }, filepath)
            print(f"💾 Melhor agente salvo em {filepath}")
    
    def load_best(self, filepath):
        """Carrega o melhor agente e repopula."""
        checkpoint = torch.load(filepath)
        
        self.best_agent = ExplorerBrain(
            checkpoint['input_size'],
            checkpoint['hidden_size'],
            checkpoint['output_size']
        )
        self.best_agent.load_state_dict(checkpoint['state_dict'])
        self.best_score = checkpoint['score']
        self.generation = checkpoint['generation']
        
        # Repopular com cópias mutadas
        for i, agent in enumerate(self.agents):
            agent.copy_from(self.best_agent)
            if i > 0:
                agent.mutate()
        
        print(f"📂 Carregado agente da geração {self.generation} com score {self.best_score}")
