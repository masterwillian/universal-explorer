"""
🤖 IA EXPLORADORA - Evolução Natural
=====================================

Uma IA que aprende a explorar um grid 3x3 usando algoritmo evolutivo.

Objetivo: Visitar todos os 9 blocos no menor número de passos possível.
Meta: 9 passos (ou menos!)

Como funciona:
1. Criamos 10.000 redes neurais (agentes)
2. Cada uma tenta explorar o grid
3. A que fizer em menos passos é a "campeã"
4. Copiamos ela 10.000 vezes com pequenas mutações
5. Repetimos até atingir a meta

Uso:
    python main.py train      - Treina a IA
    python main.py demo       - Demonstra o melhor agente
    python main.py visualize  - Visualização gráfica
"""

import sys
import os

# Adicionar diretório ao path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evolution import EvolutionEngine
from visualizer import ExplorerVisualizer
from environment import GridWorld
from neural_network import ExplorerBrain


def train(num_generations=500, population_size=10000):
    """Treina a IA exploradora."""
    print("\n" + "=" * 60)
    print("   🧬 TREINAMENTO DA IA EXPLORADORA")
    print("=" * 60)
    
    engine = EvolutionEngine(
        population_size=population_size,
        mutation_rate=0.1,
        mutation_strength=0.3,
        max_steps_per_episode=50
    )
    
    # Tentar continuar de onde parou
    engine.load_checkpoint()
    
    # Treinar
    engine.train(
        num_generations=num_generations,
        save_every=10,
        verbose=True
    )
    
    return engine


def demo():
    """Demonstra o melhor agente no console."""
    print("\n" + "=" * 60)
    print("   🎬 DEMONSTRAÇÃO DA IA EXPLORADORA")
    print("=" * 60)
    
    checkpoint_path = "checkpoints/best_explorer_latest.pt"
    
    if not os.path.exists(checkpoint_path):
        print("\n❌ Nenhum agente treinado encontrado!")
        print("   Execute primeiro: python main.py train")
        return
    
    # Carregar agente
    import torch
    checkpoint = torch.load(checkpoint_path)
    
    agent = ExplorerBrain(
        checkpoint['input_size'],
        checkpoint['hidden_size'],
        checkpoint['output_size']
    )
    agent.load_state_dict(checkpoint['state_dict'])
    
    print(f"\n📊 Agente da Geração {checkpoint['generation']}")
    print(f"🏆 Score: {checkpoint['score']} passos\n")
    
    action_names = ['⬆️ Cima', '⬇️ Baixo', '⬅️ Esquerda', '➡️ Direita']
    
    for episode in range(3):
        print(f"\n{'─' * 40}")
        print(f"   Episódio {episode + 1}")
        print(f"{'─' * 40}")
        
        env = GridWorld()
        state = env.reset()
        env.render()
        
        done = False
        step = 0
        
        while not done and step < 30:
            action = agent.get_action(state, deterministic=True)
            print(f"Ação: {action_names[action]}")
            
            state, done, info = env.step(action)
            env.render()
            step += 1
            
            input("Pressione Enter para próximo passo...")
        
        if done:
            print(f"✅ Grid completo em {info['steps']} passos!")
        else:
            print(f"❌ Não completou ({info['cells_visited']}/9 visitados)")


def visualize():
    """Visualização gráfica com matplotlib."""
    checkpoint_path = "checkpoints/best_explorer_latest.pt"
    
    if not os.path.exists(checkpoint_path):
        print("\n❌ Nenhum agente treinado encontrado!")
        print("   Execute primeiro: python main.py train")
        return
    
    viz = ExplorerVisualizer(checkpoint_path)
    viz.animate_episode(save_path="explorer_demo.gif")


def quick_test():
    """Teste rápido com população média."""
    print("\n" + "=" * 60)
    print("   🧪 TESTE RÁPIDO (1000 agentes, 100 gerações)")
    print("=" * 60)
    
    # Limpar checkpoints antigos
    import shutil
    if os.path.exists("checkpoints"):
        shutil.rmtree("checkpoints")
    
    engine = EvolutionEngine(
        population_size=1000,
        mutation_rate=0.15,
        mutation_strength=0.5,
        max_steps_per_episode=30,
        elite_ratio=0.1  # Top 10% elite
    )
    
    engine.train(
        num_generations=100,
        save_every=20,
        verbose=True
    )
    
    engine.demonstrate_best(num_episodes=2)


def print_help():
    """Mostra ajuda."""
    print(__doc__)
    print("\nComandos disponíveis:")
    print("  python main.py train     - Treina a IA (10.000 agentes)")
    print("  python main.py demo      - Demonstra o melhor agente")
    print("  python main.py visualize - Visualização gráfica")
    print("  python main.py test      - Teste rápido (100 agentes)")
    print("  python main.py help      - Mostra esta ajuda")


def main():
    """Ponto de entrada principal."""
    if len(sys.argv) < 2:
        # Sem argumentos, inicia treinamento
        train()
        return
    
    command = sys.argv[1].lower()
    
    commands = {
        'train': train,
        'demo': demo,
        'visualize': visualize,
        'viz': visualize,
        'test': quick_test,
        'help': print_help,
        '-h': print_help,
        '--help': print_help
    }
    
    if command in commands:
        commands[command]()
    else:
        print(f"❌ Comando desconhecido: {command}")
        print_help()


if __name__ == "__main__":
    main()
