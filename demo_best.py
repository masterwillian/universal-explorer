"""
Visualizar o melhor agente treinado.
"""

import torch
import time
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')


class MegaBrain:
    def __init__(self, grid_size=4, hidden=256):
        self.grid_size = grid_size
        self.input_size = 31  # 25(Local) + 4(Valid) + 2(GPS)
        self.hidden = hidden
        
        self.w1 = torch.randn(self.input_size, hidden, device=device) * 0.3
        self.b1 = torch.zeros(hidden, device=device)
        self.w2 = torch.randn(hidden, hidden, device=device) * 0.3
        self.b2 = torch.zeros(hidden, device=device)
        self.w3 = torch.randn(hidden, 4, device=device) * 0.3
        self.b3 = torch.zeros(4, device=device)
    
    def forward(self, x):
        import torch.nn.functional as F
        h1 = F.relu(x @ self.w1 + self.b1)
        h2 = F.relu(h1 @ self.w2 + self.b2)
        return h2 @ self.w3 + self.b3
    
    def set_params(self, p):
        i = 0
        s = self.input_size * self.hidden
        self.w1 = p[i:i+s].view(self.input_size, self.hidden); i += s
        self.b1 = p[i:i+self.hidden]; i += self.hidden
        s = self.hidden * self.hidden
        self.w2 = p[i:i+s].view(self.hidden, self.hidden); i += s
        self.b2 = p[i:i+self.hidden]; i += self.hidden
        s = self.hidden * 4
        self.w3 = p[i:i+s].view(self.hidden, 4); i += s
        self.b3 = p[i:]
    
    @classmethod
    def load(cls, path):
        data = torch.load(path, map_location=device, weights_only=False)
        brain = cls(data['grid_size'], data['hidden'])
        brain.set_params(data['params'])
        return brain


class SimpleEnv:
    def __init__(self, grid_size):
        self.grid_size = grid_size
        self.total_cells = grid_size * grid_size
        self.moves = torch.tensor([[-1,0], [1,0], [0,-1], [0,1]], device=device)
    
    def reset(self, start_row=None, start_col=None):
        if start_row is not None:
            self.pos = torch.tensor([[start_row, start_col]], device=device)
        else:
            self.pos = torch.randint(0, self.grid_size, (1, 2), device=device)
        
        self.visited = torch.zeros(1, self.total_cells, device=device)
        idx = self.pos[0, 0] * self.grid_size + self.pos[0, 1]
        self.visited[0, idx] = 1.0
        
        self.steps = 0
        self.cells = 1
        self.done = False
        self.dead = False
        
        return self._state()
    
    def _state(self):
        # Universal Vision: 5x5 Local Grid + 4 Valid Moves
        # 1. Local Vision
        pad = 2
        padded_size = self.grid_size + 2 * pad
        padded_grid = torch.full((padded_size, padded_size), -1.0, device=device)
        
        # Fill grid
        # self.visited is [1, total]
        visited_grid = self.visited.view(self.grid_size, self.grid_size)
        padded_grid[pad:pad+self.grid_size, pad:pad+self.grid_size] = visited_grid
        
        # Crop 5x5
        cx, cy = self.pos[0, 0] + pad, self.pos[0, 1] + pad
        crop = padded_grid[cx-2:cx+3, cy-2:cy+3].flatten().unsqueeze(0)  # [1, 25]
        
        # 2. Valid moves
        valid_moves = torch.zeros(1, 4, device=device)
        for i, move in enumerate(self.moves):
            p = self.pos + move
            in_bounds = (
                (p[0, 0] >= 0) and (p[0, 0] < self.grid_size) and
                (p[0, 1] >= 0) and (p[0, 1] < self.grid_size)
            )
            is_new = False
            if in_bounds:
                idx = p[0, 0] * self.grid_size + p[0, 1]
                is_new = (self.visited[0, idx] == 0)
            
            if in_bounds and is_new:
                valid_moves[0, i] = 1.0
        
        # 3. GPS
        pos_norm = self.pos.float() / max(1, self.grid_size - 1)
        
        return torch.cat([crop, valid_moves, pos_norm], dim=1)
    
    def step(self, action):
        new_pos = self.pos + self.moves[action]
        
        hit_wall = (
            new_pos[0, 0] < 0 or new_pos[0, 0] >= self.grid_size or
            new_pos[0, 1] < 0 or new_pos[0, 1] >= self.grid_size
        )
        
        if hit_wall:
            self.dead = True
            self.steps += 1
            return self._state()
        
        self.pos = new_pos
        idx = self.pos[0, 0] * self.grid_size + self.pos[0, 1]
        
        if self.visited[0, idx] == 1.0:
            self.dead = True
            self.steps += 1
            return self._state()
        
        self.visited[0, idx] = 1.0
        self.steps += 1
        self.cells += 1
        
        if self.cells >= self.total_cells:
            self.done = True
        
        return self._state()


def render(env, action_name=""):
    pos = env.pos[0].cpu().numpy()
    visited = env.visited[0].cpu().numpy()
    
    clear_screen()
    print(f"\n{'='*50}")
    print(f"  🎮 DEMO - LEVEL {env.grid_size}x{env.grid_size}")
    print(f"{'='*50}")
    
    if action_name:
        print(f"\n  Ação: {action_name}")
    
    print(f"\n  Passo: {env.steps} | Células: {env.cells}/{env.total_cells}")
    print("  ┌" + "───┬" * (env.grid_size - 1) + "───┐")
    
    for i in range(env.grid_size):
        row = "  │"
        for j in range(env.grid_size):
            idx = i * env.grid_size + j
            if pos[0] == i and pos[1] == j:
                row += " 🤖│"
            elif visited[idx]:
                row += " ✅│"
            else:
                row += " ⬜│"
        print(row)
        if i < env.grid_size - 1:
            print("  ├" + "───┼" * (env.grid_size - 1) + "───┤")
    print("  └" + "───┴" * (env.grid_size - 1) + "───┘")


def demo(brain, grid_size=4, speed=0.3):
    """Roda uma demonstração visual."""
    env = SimpleEnv(grid_size)
    state = env.reset()
    
    actions_names = ['⬆️ CIMA', '⬇️ BAIXO', '⬅️ ESQ', '➡️ DIR']
    
    render(env)
    time.sleep(speed)
    
    # Dynamic max_steps: grid² * 2 para dar margem de exploração
    max_steps = grid_size * grid_size * 2
    
    for _ in range(max_steps):
        with torch.no_grad():
            logits = brain.forward(state)
            action = logits.argmax(dim=1).item()
        
        state = env.step(action)
        render(env, actions_names[action])
        
        if env.dead:
            print(f"\n  💀 MORREU após {env.cells} células!")
            break
        
        if env.done:
            optimal = grid_size * grid_size - 1
            if env.steps == optimal:
                print(f"\n  🏆 PERFEITO! {env.steps} passos!")
            else:
                print(f"\n  ✅ Completou em {env.steps} passos (ótimo: {optimal})")
            break
        
        time.sleep(speed)
    
    return env.cells, env.steps, env.done


def main():
    from pathlib import Path
    
    save_path = Path("saves/universal.pt")
    
    if not save_path.exists():
        print("  ❌ Nenhum save encontrado!")
        return
    
    print(f"  📂 Carregando: {save_path}")
    brain = MegaBrain.load(save_path)
    
    print(f"\n  Rede: {brain.grid_size}x{brain.grid_size}, {brain.hidden} neurônios")
    input("\n  ▶ ENTER para ver a demo...")
    
    # Rodar várias demos
    for i in range(5):
        cells, steps, done = demo(brain, brain.grid_size, speed=0.2)
        
        if i < 4:
            input(f"\n  ▶ ENTER para próxima demo ({i+2}/5)...")


if __name__ == "__main__":
    main()
