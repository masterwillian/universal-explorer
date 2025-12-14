# Universal Explorer 🤖

Uma IA evolutiva que aprende a explorar grids de qualquer tamanho (3x3 até 10x10) usando neuroevolução avançada.

## 🎯 O Que É

Uma rede neural que aprende sozinha a preencher completamente qualquer grid retangular, descobrindo o padrão ótimo de navegação (serpentina) através de evolução.

## ✨ Características

- **Generalização**: Um único modelo funciona em grids de 3x3 até 10x10
- **OpenAI ES**: Usa Evolutionary Strategies para evolução direcionada
- **Mutação Adaptativa**: Forte no início (exploração), suave depois (refinamento)
- **Multi-Grid Training**: Treina em múltiplos tamanhos simultaneamente
- **GPU Accelerated**: Usa PyTorch com CUDA para treinar milhões de agentes em paralelo

## 🚀 Como Usar

### Treinar
```bash
python ultra_trainer.py
```

### Ver Demo
```bash
python demo_best.py
```

## 📊 Arquitetura

```
Input (31 neurônios):
├── 5x5 Local Vision (25)
├── Valid Moves (4)
└── GPS Position (2)

Hidden Layers:
├── 256 neurons (ReLU)
└── 256 neurons (ReLU)

Output (4 neurônios):
└── [Cima, Baixo, Esquerda, Direita]
```

## 🧬 Técnicas de Neuroevolução

1. **OpenAI ES** - Estima gradientes através de ruído para evolução direcionada
2. **Elitismo + Crossover** - Preserva os melhores e combina genes
3. **Mutação por Fases**:
   - Fase 1 (Gen 1-50): Exploração forte
   - Fase 2 (Gen 51-150): Transição
   - Fase 3 (Gen 151+): Refinamento com ES dominante

## 📁 Arquivos Principais

| Arquivo | Descrição |
|---------|-----------|
| `ultra_trainer.py` | Sistema de treinamento completo |
| `demo_best.py` | Visualização da IA treinada |
| `saves/universal.pt` | Modelo treinado |

## 🎮 Resultado

A IA descobriu sozinha a estratégia ótima de serpentina para preencher grids, demonstrando aprendizado real em vez de memorização.

## 📋 Requisitos

- Python 3.8+
- PyTorch 2.0+
- CUDA (opcional, mas recomendado)

```bash
pip install torch
```

## 📜 Licença

MIT
