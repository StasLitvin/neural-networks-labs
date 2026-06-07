import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
import time

TIME_IN_MINUTES = 5

def update_timer():
    global remaining_time
    if remaining_time > 0:
        minutes, seconds = divmod(remaining_time, 60)
        time_str = f"{minutes:02}:{seconds:02}"
        timer_label.config(text=time_str)
        remaining_time -= 1
        root.after(1000, update_timer)
    else:
        messagebox.showinfo("Таймер", "Время вышло!")

def start_timer():
    global remaining_time
    remaining_time = TIME_IN_MINUTES * 60
    update_timer()

root = tk.Tk()
root.title("Таймер с фоном")

background_image = Image.open("a.png")
background_photo = ImageTk.PhotoImage(background_image)

canvas = tk.Canvas(root, width=background_image.width, height=background_image.height)
canvas.pack(fill="both", expand=True)
canvas.create_image(0, 0, image=background_photo, anchor="nw")

timer_label = tk.Label(root, text="00:00", font=("Helvetica", 288), bg="white")
timer_label.place(relx=0.5, rely=0.4, anchor="center")

start_button = tk.Button(root, text="Старт", font=("Helvetica", 36), command=start_timer)
start_button.place(relx=0.5, rely=0.8, anchor="center")

remaining_time = 0

root.mainloop()
