import numpy as np

class MinesweeperGame:
    def __init__(self, rows=10, cols=10, mines=10, seed=None, rewards=None):
        self.rows = rows
        self.cols = cols
        self.num_mines = mines
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        
        # Default rewards if not provided
        self.rewards = rewards if rewards else {
            'win': 5.0,
            'reveal_mine': -1.5,
            'reveal_safe': 0.3,
            'flag_correct': 0.5,
            'flag_incorrect': -1.0
        }
        
        self.grid = np.zeros((rows, cols), dtype=int) # 0: empty, 1: mine
        self.revealed = np.zeros((rows, cols), dtype=bool)
        self.flagged = np.zeros((rows, cols), dtype=bool)
        self.counts = np.zeros((rows, cols), dtype=int)
        
        self.game_over = False
        self.won = False
        self.first_move = True

    def reset(self, seed=None):
        if seed is not None:
            self.seed = seed
            self.rng = np.random.default_rng(seed)
        
        self.grid.fill(0)
        self.revealed.fill(False)
        self.flagged.fill(False)
        self.counts.fill(0)
        self.game_over = False
        self.won = False
        self.first_move = True
        
        # Defer mine placement
        return self.get_state()

    def _place_mines(self, safe_r=None, safe_c=None):
        # Place mines, ensuring (safe_r, safe_c) is not a mine
        
        possible_indices = list(range(self.rows * self.cols))
        if safe_r is not None and safe_c is not None:
            safe_idx = safe_r * self.cols + safe_c
            if safe_idx in possible_indices:
                possible_indices.remove(safe_idx)
        
        indices = self.rng.choice(possible_indices, self.num_mines, replace=False)
        self.grid.flat[indices] = 1

    def _calculate_counts(self):
        # Vectorized neighbor counting
        # Pad grid with 0s
        padded = np.pad(self.grid, 1, mode='constant')
        
        # Sum all 8 neighbors
        self.counts = (
            padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:] +
            padded[1:-1, :-2]                    + padded[1:-1, 2:] +
            padded[2:, :-2]  + padded[2:, 1:-1]  + padded[2:, 2:]
        )

    def step(self, action):
        """
        Action:
        0 to rows*cols-1: Reveal cell
        rows*cols to 2*rows*cols-1: Flag/Unflag cell
        """
        if self.game_over:
            return self.get_state(), 0, True, {'outcome': 'already_over'}

        r, c = divmod(action % (self.rows * self.cols), self.cols)
        is_flag_action = action >= (self.rows * self.cols)
        
        reward = 0
        
        if is_flag_action:
            if not self.revealed[r, c]:
                self.flagged[r, c] = not self.flagged[r, c]
                # Flagging logic
                if self.grid[r, c] == 1:
                    reward = self.rewards['flag_correct']
                else:
                    reward = self.rewards['flag_incorrect']
                    self.game_over = True
                    self.won = False
        else:
            # Reveal action
            if self.first_move:
                self._place_mines(safe_r=r, safe_c=c)
                self._calculate_counts()
                self.first_move = False

            if self.flagged[r, c]:
                pass # Cannot reveal flagged cell
            elif self.revealed[r, c]:
                pass # Already revealed
            else:
                if self.grid[r, c] == 1:
                    # Hit mine
                    self.revealed[r, c] = True
                    self.game_over = True
                    self.won = False
                    reward = self.rewards['reveal_mine']
                else:
                    # Safe
                    revealed_count = self._flood_fill(r, c)
                    reward = revealed_count * self.rewards['reveal_safe']
                    
                    # Check win
                    if np.sum(self.revealed) == (self.rows * self.cols - self.num_mines):
                        self.game_over = True
                        self.won = True
                        reward += self.rewards['win']

        return self.get_state(), reward, self.game_over, {'won': self.won}

    def _flood_fill(self, r, c):
        # Stack-based flood fill
        stack = [(r, c)]
        count = 0
        
        while stack:
            curr_r, curr_c = stack.pop()
            
            if not (0 <= curr_r < self.rows and 0 <= curr_c < self.cols):
                continue
            if self.revealed[curr_r, curr_c] or self.flagged[curr_r, curr_c]:
                continue
                
            self.revealed[curr_r, curr_c] = True
            count += 1
            
            if self.counts[curr_r, curr_c] == 0:
                # Add neighbors
                for dr in [-1, 0, 1]:
                    for dc in [-1, 0, 1]:
                        if dr == 0 and dc == 0: continue
                        stack.append((curr_r + dr, curr_c + dc))
                        
        return count

    def get_state(self):
        # Return (3, rows, cols)
        # Channel 0: Revealed (0/1)
        # Channel 1: Flagged (0/1)
        # Channel 2: Counts (0-8), masked by revealed. Unrevealed = -1 or just 0?
        # Requirement said: "revealed numbers (0-8) with a sentinel for unrevealed"
        # Let's use -1 for unrevealed in the counts channel.
        
        state = np.zeros((3, self.rows, self.cols), dtype=np.int8)
        state[0] = self.revealed.astype(int)
        state[1] = self.flagged.astype(int)
        
        # Channel 2: Counts where revealed, else -1
        state[2] = np.where(self.revealed, self.counts, -1)
        
        return state

    def render_ansi(self):
        output = []
        output.append("   " + " ".join(f"{i}" for i in range(self.cols)))
        output.append("  " + "--" * self.cols)
        
        for r in range(self.rows):
            row_str = f"{r}| "
            for c in range(self.cols):
                if self.flagged[r, c]:
                    row_str += "F "
                elif not self.revealed[r, c]:
                    row_str += ". "
                elif self.grid[r, c] == 1:
                    row_str += "* "
                else:
                    cnt = self.counts[r, c]
                    row_str += f"{cnt} " if cnt > 0 else "  "
            output.append(row_str)
        return "\n".join(output)
