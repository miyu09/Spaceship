import pygame
import random
import sys
import cv2
from ultralytics import YOLO

# --- Initialize ---
pygame.init()
WIDTH, HEIGHT = 500, 700
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Space with YOLO Control")

clock = pygame.time.Clock()

# --- Fonts ---
font = pygame.font.SysFont(None, 36)
big_font = pygame.font.SysFont(None, 72)

# --- Load Images ---
background_img = pygame.image.load("background.jpg").convert()
player_car_img = pygame.image.load("player.jpg").convert_alpha()
obstacle_images = {
    "red": pygame.image.load("ufo.png").convert_alpha(),
    "green": pygame.image.load("meteor.png").convert_alpha(),
    "yellow": pygame.image.load("ailen.jpg").convert_alpha()
}

# --- Car & Obstacles ---
car_width, car_height = player_car_img.get_size()
obstacle_types = [
    {"width": obstacle_images["red"].get_width(), "height": obstacle_images["red"].get_height(), "image": obstacle_images["red"]},
    {"width": obstacle_images["green"].get_width(), "height": obstacle_images["green"].get_height(), "image": obstacle_images["green"]},
    {"width": obstacle_images["yellow"].get_width(), "height": obstacle_images["yellow"].get_height(), "image": obstacle_images["yellow"]}
]
obstacle_speed = 4

# --- Game State ---
def reset_game():
    global car, obstacles, score
    car = pygame.Rect(WIDTH//2 - car_width//2, HEIGHT - 120, car_width, car_height)
    obstacles = []
    score = 0

reset_game()
game_over = False

# --- YOLO ---
model = YOLO('yolov8n-pose.pt')  # ตรวจจับท่าทางร่างกาย
cap = cv2.VideoCapture(0)  # เปลี่ยน index หรือ URL ของ DroidCam ได้

# --- Game Loop ---
running = True
while running:
    screen.blit(background_img, (0, 0))

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    move_left = False
    move_right = False
    action_text = "No Action"

    # --- YOLO Detection ---
    ret, frame = cap.read()
    if ret:
        # ไม่ flip เพื่อกล้องตรงตามปกติ
        results = model(frame)[0]

        if len(results.keypoints.xy) > 0:
            kp = results.keypoints.xy[0]
            left_hand = kp[7]
            right_hand = kp[8]
            shoulder_y = kp[5][1]

            if left_hand[1] < shoulder_y:
                move_right = True
                action_text = "Move Right"
            if right_hand[1] < shoulder_y:
                move_left = True
                action_text = "Move Left"
            if move_left and move_right:
                action_text = "Move Left & Right - Restart!"
                if game_over:
                    reset_game()
                    game_over = False

        # --- แสดงกล้อง ---
        cv2.putText(frame, action_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow("Camera", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            running = False

    keys = pygame.key.get_pressed()
    if keys[pygame.K_q]:
        running = False

    if not game_over:
        # --- Movement ---
        if move_left and car.left > 0:
            car.move_ip(-8, 0)
        if move_right and car.right < WIDTH:
            car.move_ip(8, 0)

        # --- Spawn obstacles ---
        if random.randint(1, 50) == 1:
            obs_type = random.choice(obstacle_types)
            x_pos = random.randint(0, WIDTH - obs_type["width"])
            new_rect = pygame.Rect(x_pos, -obs_type["height"], obs_type["width"], obs_type["height"])

            overlap = False
            for obs in obstacles:
                if new_rect.colliderect(obs["rect"]):
                    overlap = True
                    break
            if not overlap:
                obstacles.append({"rect": new_rect, "image": obs_type["image"]})

        # --- Move obstacles ---
        for obs in obstacles[:]:
            obs["rect"].move_ip(0, obstacle_speed)
            if obs["rect"].top > HEIGHT:
                obstacles.remove(obs)
                score += 1

        # --- Check collision ---
        for obs in obstacles:
            if car.colliderect(obs["rect"]):
                game_over = True

        # --- Draw ---
        screen.blit(player_car_img, car.topleft)
        for obs in obstacles:
            screen.blit(obs["image"], obs["rect"].topleft)

        score_text = font.render(f"Score: {score}", True, (255, 255, 255))
        screen.blit(score_text, (10, 10))

    else:
        # --- Game Over Screen ---
        over_text = big_font.render("GAME OVER", True, (255, 255, 255))
        score_text = font.render(f"Final Score: {score}", True, (255, 255, 255))
        restart_text = font.render("Press SPACE to Restart", True, (255, 255, 255))

        screen.blit(over_text, (WIDTH//2 - over_text.get_width()//2, HEIGHT//2 - 100))
        screen.blit(score_text, (WIDTH//2 - score_text.get_width()//2, HEIGHT//2))
        screen.blit(restart_text, (WIDTH//2 - restart_text.get_width()//2, HEIGHT//2 + 50))

        if keys[pygame.K_SPACE]:
            reset_game()
            game_over = False

    pygame.display.flip()
    clock.tick(60)

# --- Cleanup ---
cap.release()
cv2.destroyAllWindows()
pygame.quit()
