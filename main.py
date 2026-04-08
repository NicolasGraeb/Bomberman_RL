import pygame

from bomber.env import BomberTestEnv


def main() -> None:
    env = BomberTestEnv()
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            else:
                env.handle_event(event)

        env.update()
        env.render()
        pygame.time.wait(100)                   

    pygame.quit()


if __name__ == "__main__":
    main()
