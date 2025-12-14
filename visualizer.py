"""
Visualizador para demonstrar a IA exploradora.
Usa matplotlib para animação visual.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation
import torch

from environment import GridWorld
from neural_network import ExplorerBrain


class ExplorerVisualizer:
    """
    Visualizador gráfico para a IA exploradora.
    """
    
    def __init__(self, agent_path=None):
        """
        Inicializa o visualizador.
        
        Args:
            agent_path: Caminho para o arquivo do agente salvo
        """
        self.agent = None
        self.env = GridWorld()
        
        if agent_path:
            self.load_agent(agent_path)
        
        # Configuração visual
        self.colors = {
            'unvisited': '#2C3E50',    # Azul escuro
            'visited': '#27AE60',       # Verde
            'agent': '#E74C3C',         # Vermelho
            'grid': '#34495E'           # Cinza
        }
    
    def load_agent(self, filepath):
        """Carrega um agente salvo."""
        checkpoint = torch.load(filepath)
        
        self.agent = ExplorerBrain(
            checkpoint['input_size'],
            checkpoint['hidden_size'],
            checkpoint['output_size']
        )
        self.agent.load_state_dict(checkpoint['state_dict'])
        
        print(f"✅ Agente carregado! Score: {checkpoint['score']}")
    
    def run_episode(self):
        """
        Executa um episódio e retorna o histórico.
        
        Returns:
            history: Lista de (posição, visitados) por passo
        """
        if self.agent is None:
            raise ValueError("Nenhum agente carregado!")
        
        history = []
        
        state = self.env.reset()
        history.append((
            self.env.position.copy(),
            self.env.visited.copy()
        ))
        
        done = False
        while not done and len(history) < 50:
            action = self.agent.get_action(state, deterministic=True)
            state, done, info = self.env.step(action)
            history.append((
                self.env.position.copy(),
                self.env.visited.copy()
            ))
        
        return history
    
    def animate_episode(self, save_path=None):
        """
        Cria uma animação do episódio.
        
        Args:
            save_path: Se fornecido, salva a animação como GIF
        """
        history = self.run_episode()
        
        fig, ax = plt.subplots(figsize=(8, 8))
        fig.patch.set_facecolor('#1A1A2E')
        ax.set_facecolor('#1A1A2E')
        
        def init():
            ax.clear()
            ax.set_xlim(-0.5, 2.5)
            ax.set_ylim(-0.5, 2.5)
            ax.set_aspect('equal')
            ax.axis('off')
            return []
        
        def update(frame):
            ax.clear()
            ax.set_xlim(-0.5, 2.5)
            ax.set_ylim(2.5, -0.5)  # Inverter Y para corresponder à matriz
            ax.set_aspect('equal')
            ax.axis('off')
            
            position, visited = history[frame]
            
            # Desenhar grid
            for i in range(3):
                for j in range(3):
                    # Cor da célula
                    if visited[i, j]:
                        color = self.colors['visited']
                    else:
                        color = self.colors['unvisited']
                    
                    # Desenhar célula
                    rect = patches.Rectangle(
                        (j - 0.4, i - 0.4), 0.8, 0.8,
                        linewidth=2,
                        edgecolor=self.colors['grid'],
                        facecolor=color,
                        alpha=0.8
                    )
                    ax.add_patch(rect)
            
            # Desenhar agente
            agent_circle = patches.Circle(
                (position[1], position[0]), 0.25,
                facecolor=self.colors['agent'],
                edgecolor='white',
                linewidth=3
            )
            ax.add_patch(agent_circle)
            
            # Título
            ax.set_title(
                f'Passo {frame} | Visitados: {int(visited.sum())}/9',
                color='white',
                fontsize=16,
                fontweight='bold'
            )
            
            return []
        
        anim = FuncAnimation(
            fig, update, init_func=init,
            frames=len(history),
            interval=500,
            blit=False
        )
        
        if save_path:
            anim.save(save_path, writer='pillow', fps=2)
            print(f"💾 Animação salva em {save_path}")
        
        plt.show()
    
    def plot_training_history(self, history):
        """
        Plota o histórico de treinamento.
        
        Args:
            history: Dicionário com dados do treinamento
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.patch.set_facecolor('#1A1A2E')
        
        for ax in axes:
            ax.set_facecolor('#1A1A2E')
            ax.tick_params(colors='white')
            ax.spines['bottom'].set_color('white')
            ax.spines['left'].set_color('white')
        
        # Gráfico de scores
        axes[0].plot(
            history['generations'],
            history['best_scores'],
            color='#E74C3C',
            linewidth=2,
            label='Melhor da Geração'
        )
        axes[0].plot(
            history['generations'],
            history['min_scores'],
            color='#27AE60',
            linewidth=2,
            label='Record Global'
        )
        axes[0].axhline(y=9, color='#F1C40F', linestyle='--', label='Meta (9 passos)')
        axes[0].set_xlabel('Geração', color='white')
        axes[0].set_ylabel('Score', color='white')
        axes[0].set_title('Evolução do Score', color='white', fontweight='bold')
        axes[0].legend(facecolor='#2C3E50', edgecolor='white', labelcolor='white')
        
        # Gráfico de média
        axes[1].plot(
            history['generations'],
            history['avg_scores'],
            color='#3498DB',
            linewidth=2
        )
        axes[1].set_xlabel('Geração', color='white')
        axes[1].set_ylabel('Score Médio', color='white')
        axes[1].set_title('Score Médio da População', color='white', fontweight='bold')
        
        plt.tight_layout()
        plt.show()


def main():
    """Demonstra o visualizador."""
    import os
    
    checkpoint_path = "checkpoints/best_explorer_latest.pt"
    
    if os.path.exists(checkpoint_path):
        viz = ExplorerVisualizer(checkpoint_path)
        viz.animate_episode(save_path="explorer_demo.gif")
    else:
        print("❌ Nenhum checkpoint encontrado!")
        print("   Execute primeiro: python evolution.py")


if __name__ == "__main__":
    main()
