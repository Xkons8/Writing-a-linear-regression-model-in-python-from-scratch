#import numpy as np
#import tkinter as tk
#("NumPy works!")
#print(np.array([1, 2, 3]))
#root=tk.Tk()
#root.title("Neural Network")
#root.geometry("400x300")
#root.mainloop()

from numpy import *

def run():
    points= genfromtxt('data,csv',delimeter=',')
    learningrate=0.0001
    initial_b=0
    initial_m=0