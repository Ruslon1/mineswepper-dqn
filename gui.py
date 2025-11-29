import pygame
import numpy as np

class MinesweeperGUI:
    def __init__(self, env, cell_size=30, fps=60):
        self.env = env
        self.rows = env.rows
        self.cols = env.cols
        self.cell_size = cell_size
        self.width = self.cols * cell_size
        self.height = self.rows * cell_size
        self.fps = fps
        
        pygame.init()
        pygame.display.set_caption("Minesweeper Agent View")
        self.screen = pygame.display.set_mode((self.width, self.height))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont('Arial', int(cell_size * 0.6), bold=True)
        
        # Colors
        self.COLOR_BG = (189, 189, 189)
        self.COLOR_HIDDEN = (189, 189, 189)
        self.COLOR_REVEALED = (220, 220, 220)
        self.COLOR_BORDER_LIGHT = (255, 255, 255)
        self.COLOR_BORDER_DARK = (128, 128, 128)
        self.COLOR_TEXT = {
            1: (0, 0, 255),    # Blue
            2: (0, 128, 0),    # Green
            3: (255, 0, 0),    # Red
            4: (0, 0, 128),    # Dark Blue
            5: (128, 0, 0),    # Maroon
            6: (0, 128, 128),  # Teal
            7: (0, 0, 0),      # Black
            8: (128, 128, 128) # Gray
        }
        self.COLOR_MINE = (0, 0, 0)
        self.COLOR_FLAG = (255, 0, 0)

    def render(self):
        self.screen.fill(self.COLOR_BG)
        
        # Get state from env.game directly for rendering truth
        # We can access env.game.revealed, env.game.flagged, env.game.grid, env.game.counts
        
        for r in range(self.rows):
            for c in range(self.cols):
                x = c * self.cell_size
                y = r * self.cell_size
                rect = pygame.Rect(x, y, self.cell_size, self.cell_size)
                
                is_revealed = self.env.game.revealed[r, c]
                is_flagged = self.env.game.flagged[r, c]
                is_mine = self.env.game.grid[r, c] == 1
                count = self.env.game.counts[r, c]
                
                if is_revealed:
                    # Draw revealed cell
                    pygame.draw.rect(self.screen, self.COLOR_REVEALED, rect)
                    pygame.draw.rect(self.screen, self.COLOR_BORDER_DARK, rect, 1)
                    
                    if is_mine:
                        # Draw mine
                        pygame.draw.circle(self.screen, self.COLOR_MINE, 
                                         (x + self.cell_size//2, y + self.cell_size//2), 
                                         self.cell_size//4)
                    elif count > 0:
                        # Draw number
                        text = self.font.render(str(count), True, self.COLOR_TEXT.get(count, (0,0,0)))
                        text_rect = text.get_rect(center=rect.center)
                        self.screen.blit(text, text_rect)
                        
                else:
                    # Draw hidden cell (raised look)
                    pygame.draw.rect(self.screen, self.COLOR_HIDDEN, rect)
                    
                    # 3D effect borders
                    # Top and Left (Light)
                    pygame.draw.line(self.screen, self.COLOR_BORDER_LIGHT, (x, y), (x + self.cell_size, y), 2)
                    pygame.draw.line(self.screen, self.COLOR_BORDER_LIGHT, (x, y), (x, y + self.cell_size), 2)
                    # Bottom and Right (Dark)
                    pygame.draw.line(self.screen, self.COLOR_BORDER_DARK, (x, y + self.cell_size), (x + self.cell_size, y + self.cell_size), 2)
                    pygame.draw.line(self.screen, self.COLOR_BORDER_DARK, (x + self.cell_size, y), (x + self.cell_size, y + self.cell_size), 2)
                    
                    if is_flagged:
                        # Draw flag
                        # Simple triangle
                        points = [
                            (x + self.cell_size * 0.3, y + self.cell_size * 0.2),
                            (x + self.cell_size * 0.7, y + self.cell_size * 0.35),
                            (x + self.cell_size * 0.3, y + self.cell_size * 0.5)
                        ]
                        pygame.draw.polygon(self.screen, self.COLOR_FLAG, points)
                        # Pole
                        pygame.draw.line(self.screen, (0,0,0), 
                                       (x + self.cell_size * 0.3, y + self.cell_size * 0.2),
                                       (x + self.cell_size * 0.3, y + self.cell_size * 0.8), 2)

        pygame.display.flip()

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
        return True
        
    def wait(self, ms):
        pygame.time.wait(ms)
