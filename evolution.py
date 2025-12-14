"""
Sistema de Evolução Natural para a IA Exploradora.

Implementa o algoritmo evolutivo MELHORADO:
1. Avaliar todos os agentes
2. Manter os N melhores (elitismo)
3. Copiar os campeões com mutações
4. Mutação adaptativa (mais agressiva se estagnado)
5. Repetir
"""

import numpy as np
import torch
import time
from pathlib import Path

from environment import GridWorld, VectorizedGridWorld
from neural_network import ExplorerBrain, Population


class EvolutionEngine:
    """
    Motor de evolução para treinar a IA exploradora.
    Usa elitismo e mutação adaptativa para convergir mais rápido.
    """
    
    def __init__(
        self,
        population_size=10000,
        mutation_rate=0.1,
        mutation_strength=0.3,
        max_steps_per_episode=50,
        elite_ratio=0.05  # Top 5% são elite
    ):
        """
        Inicializa o motor de evolução.
        
        Args:
            population_size: Número de agentes na população
            mutation_rate: Probabilidade de mutação por peso
            mutation_strength: Magnitude da mutação
            max_steps_per_episode: Máximo de passos antes de penalizar
            elite_ratio: Proporção de elite a manter
        """
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.mutation_strength = mutation_strength
        self.max_steps = max_steps_per_episode
        self.elite_count = max(1, int(population_size * elite_ratio))
        
        # Criar população
        self.population = Population(size=population_size)
        
        # Histórico de evolução
        self.history = {
            'generations': [],
            'best_scores': [],
            'avg_scores': [],
            'min_scores': []
        }
        
        # Para mutação adaptativa (MAIOR = MELHOR agora)
        self.stagnation_counter = 0
        self.last_best_score = 0  # Começa em 0 pois maior = melhor
        
        # Diretório para salvar checkpoints
        self.save_dir = Path("checkpoints")
        self.save_dir.mkdir(exist_ok=True)
    
    def evaluate_population_fast(self):
        """
        Avalia toda a população de forma otimizada.
        
        NOVO SISTEMA DE PONTUAÇÃO:
        - Mais pontos = melhor
        - Menos passos = mais pontos
        - Bônus por completar o grid
        - Pontos por cada célula visitada
        
        Returns:
            scores: Array de scores de cada agente (MAIOR = MELHOR)
        """
        scores = np.zeros(self.population_size)
        
        # Processar em batches para melhor performance
        batch_size = 1000
        
        for batch_start in range(0, self.population_size, batch_size):
            batch_end = min(batch_start + batch_size, self.population_size)
            batch_agents = self.population.agents[batch_start:batch_end]
            current_batch_size = len(batch_agents)
            
            # Criar ambientes para o batch
            envs = VectorizedGridWorld(current_batch_size)
            states = envs.reset()
            
            # Simular episódios
            for step in range(self.max_steps):
                # Obter ações de cada agente
                actions = np.zeros(current_batch_size, dtype=np.int32)
                
                # Converter estados para tensor
                states_tensor = torch.FloatTensor(states)
                
                for i, agent in enumerate(batch_agents):
                    if not envs.done[i]:
                        with torch.no_grad():
                            logits = agent.forward(states_tensor[i:i+1])
                            actions[i] = logits.argmax(dim=-1).item()
                
                # Executar passos
                states, dones, info = envs.step(actions)
                
                # Se todos terminaram, sair do loop
                if np.all(envs.done):
                    break
            
            # NOVO CÁLCULO DE PONTUAÇÃO (MAIOR = MELHOR)
            # Objetivo: incentivar menos passos para visitar mais células
            for i in range(current_batch_size):
                cells = envs.cells_visited[i]
                steps = envs.steps[i]
                
                # Pontuação baseada em EFICIÊNCIA
                # Passos úteis = células visitadas - 1 (primeira célula é grátis)
                useful_steps = cells - 1
                wasted_steps = steps - useful_steps
                
                if envs.done[i]:
                    # COMPLETOU! Pontuação máxima baseada em eficiência
                    # Perfeito: 8 passos para visitar 9 células = 0 passos desperdiçados
                    # Fórmula: 1000 - (passos desperdiçados * 100)
                    scores[batch_start + i] = 1000 - (wasted_steps * 100)
                else:
                    # Não completou: pontos por células + penalidade por desperdício
                    # Incentiva explorar mais células
                    scores[batch_start + i] = (cells * 50) - (wasted_steps * 10)
        
        return scores
    
    def run_generation(self):
        """
        Executa uma geração de evolução COM ELITISMO.
        
        Elitismo: mantém os N melhores intactos e usa-os para reprodução.
        Mutação adaptativa: aumenta mutação se estagnado.
        
        PONTUAÇÃO: MAIOR = MELHOR (menos passos = mais pontos)
        
        Returns:
            best_score: Melhor score desta geração (MAIOR = MELHOR)
            avg_score: Score médio
        """
        # Avaliar população
        scores = self.evaluate_population_fast()
        
        # Estatísticas (MAIOR = MELHOR agora)
        best_score = np.max(scores)
        avg_score = np.mean(scores)
        
        # Verificar estagnação para mutação adaptativa (MAIOR = MELHOR)
        if best_score > self.last_best_score:
            self.stagnation_counter = 0
            self.last_best_score = best_score
        else:
            self.stagnation_counter += 1
        
        # Mutação adaptativa: aumenta se estagnado demais
        current_mutation_rate = self.mutation_rate
        current_mutation_strength = self.mutation_strength
        
        if self.stagnation_counter > 10:
            current_mutation_rate = min(0.5, self.mutation_rate * 2)
            current_mutation_strength = min(1.0, self.mutation_strength * 2)
        
        if self.stagnation_counter > 20:
            current_mutation_rate = min(0.8, self.mutation_rate * 3)
            current_mutation_strength = min(1.5, self.mutation_strength * 3)
        
        # ELITISMO: Ordenar por score DECRESCENTE (maior primeiro) e manter os melhores
        sorted_indices = np.argsort(scores)[::-1]  # Inverter para maior primeiro
        elite_indices = sorted_indices[:self.elite_count]
        
        # Salvar redes da elite
        elite_agents = [self.population.agents[i].clone() for i in elite_indices]
        
        # Atualizar melhor global (MAIOR = MELHOR)
        self.population.generation += 1
        if best_score > self.population.best_score:
            self.population.best_score = best_score
            self.population.best_agent = elite_agents[0].clone()
            print(f"🏆 Nova melhor IA encontrada! Pontos: {best_score:.0f}")
        
        # Repopular: usar elite como pais para toda população
        for i in range(self.population_size):
            # Escolher um pai aleatório da elite
            parent_idx = i % self.elite_count
            parent = elite_agents[parent_idx]
            
            self.population.agents[i].copy_from(parent)
            
            # Não mutar os primeiros (manter elite intacta)
            if i >= self.elite_count:
                self.population.agents[i].mutate(
                    current_mutation_rate,
                    current_mutation_strength
                )
        
        # Registrar histórico
        self.history['generations'].append(self.population.generation)
        self.history['best_scores'].append(best_score)
        self.history['avg_scores'].append(avg_score)
        self.history['min_scores'].append(self.population.best_score)
        
        return best_score, avg_score
    
    def train(self, num_generations=100, save_every=10, verbose=True):
        """
        Treina a população por várias gerações.
        
        Args:
            num_generations: Número de gerações para treinar
            save_every: Salvar checkpoint a cada N gerações
            verbose: Mostrar progresso
        """
        # Nova pontuação:
        # - Completou: 1000 - (passos_desperdiçados * 100)
        # - Não completou: (células * 50) - (passos_desperdiçados * 10)
        # Perfeito = 1000 pts (9 células em 8 passos)
        
        print(f"\n🚀 Iniciando treinamento com {self.population_size} agentes")
        print(f"📊 Sistema de pontuação:")
        print(f"   - Completou: 1000 - (passos desperdiçados × 100)")
        print(f"   - Não completou: (células × 50) - (passos desperdiçados × 10)")
        print(f"   - Meta: 1000 pontos (completar em 8 passos perfeitos)\n")
        
        start_time = time.time()
        
        for gen in range(num_generations):
            gen_start = time.time()
            
            best_score, avg_score = self.run_generation()
            
            gen_time = time.time() - gen_start
            
            if verbose:
                print(
                    f"Geração {self.population.generation:4d} | "
                    f"Melhor: {best_score:6.0f} pts | "
                    f"Média: {avg_score:6.0f} pts | "
                    f"Record: {self.population.best_score:6.0f} pts | "
                    f"Tempo: {gen_time:.2f}s"
                )
            
            # Salvar checkpoint
            if (gen + 1) % save_every == 0:
                self.save_checkpoint()
            
            # Objetivo alcançado! (pelo menos 800 pontos = completou com no máximo 2 passos desperdiçados)
            if self.population.best_score >= 800:
                print(f"\n🎉 OBJETIVO ALCANÇADO! Pontos: {self.population.best_score:.0f}")
                self.save_checkpoint()
                break
        
        total_time = time.time() - start_time
        print(f"\n⏱️ Treinamento completo em {total_time:.2f}s")
        print(f"🏆 Melhor pontuação final: {self.population.best_score:.0f}")
    
    def save_checkpoint(self):
        """Salva o estado atual do treinamento."""
        filepath = self.save_dir / f"best_explorer_gen{self.population.generation}.pt"
        self.population.save_best(str(filepath))
        
        # Também salvar como "latest"
        latest_path = self.save_dir / "best_explorer_latest.pt"
        self.population.save_best(str(latest_path))
    
    def load_checkpoint(self, filepath=None):
        """Carrega um checkpoint salvo."""
        if filepath is None:
            filepath = self.save_dir / "best_explorer_latest.pt"
        
        if Path(filepath).exists():
            self.population.load_best(str(filepath))
        else:
            print(f"⚠️ Checkpoint não encontrado: {filepath}")
    
    def demonstrate_best(self, num_episodes=3):
        """
        Demonstra o melhor agente encontrado.
        
        Args:
            num_episodes: Número de episódios para demonstrar
        """
        if self.population.best_agent is None:
            print("❌ Nenhum agente treinado ainda!")
            return
        
        print(f"\n🎬 Demonstração do Melhor Agente (Score: {self.population.best_score})\n")
        
        agent = self.population.best_agent
        action_names = ['⬆️ Cima', '⬇️ Baixo', '⬅️ Esquerda', '➡️ Direita']
        
        for ep in range(num_episodes):
            print(f"═══ Episódio {ep + 1} ═══")
            
            env = GridWorld()
            state = env.reset()
            env.render()
            
            done = False
            while not done:
                action = agent.get_action(state, deterministic=True)
                print(f"Ação: {action_names[action]}")
                
                state, done, info = env.step(action)
                env.render()
                
                if info['steps'] > 20:  # Segurança
                    break
            
            print(f"✅ Completou em {info['steps']} passos!\n")


def main():
    """Função principal para executar o treinamento."""
    
    # Configurações
    engine = EvolutionEngine(
        population_size=10000,      # 10.000 agentes
        mutation_rate=0.1,          # 10% de chance de mutação por peso
        mutation_strength=0.3,      # Magnitude das mutações
        max_steps_per_episode=50    # Máximo de passos
    )
    
    # Tentar carregar checkpoint anterior
    engine.load_checkpoint()
    
    # Treinar
    engine.train(
        num_generations=500,
        save_every=10,
        verbose=True
    )
    
    # Demonstrar resultado
    engine.demonstrate_best(num_episodes=3)


if __name__ == "__main__":
    main()
