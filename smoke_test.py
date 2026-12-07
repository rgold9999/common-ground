"""M0 verification: open a Pygame window, draw a moving circle for 3 seconds, exit cleanly."""

import sys

import pygame

WIDTH, HEIGHT = 640, 480
DURATION_S = 3.0


def main() -> int:
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Common Ground M0 smoke test")
    clock = pygame.time.Clock()

    start_ticks = pygame.time.get_ticks()
    x = 0.0
    speed = 150.0  # pixels per second

    running = True
    while running:
        dt = clock.tick(60) / 1000.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        elapsed_s = (pygame.time.get_ticks() - start_ticks) / 1000.0
        if elapsed_s >= DURATION_S:
            running = False

        x = (x + speed * dt) % WIDTH

        screen.fill((20, 20, 30))
        pygame.draw.circle(screen, (90, 200, 250), (int(x), HEIGHT // 2), 20)
        pygame.display.flip()

    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
