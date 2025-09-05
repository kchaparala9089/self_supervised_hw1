import torch
import argparse
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

def func(x,y): 
    #return x**2 + y**2  
    return -x**2 - y**2
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--momentum", type=float, default=0.0)
    parser.add_argument("--weight_decay", type=float)

    args = parser.parse_args()

    x = torch.tensor([1.0], requires_grad=True)
    y = torch.tensor([2.0], requires_grad=True)
    
    if args.weight_decay is not None:
        optimizer = torch.optim.SGD((x,y), lr = 0.1, momentum = args.momentum, weight_decay = args.weight_decay)
    else:   
        # optimizer = torch.optim.SGD((x,y), lr = 0.1, momentum = args.momentum) #define the optimizer
        print("maximizing")
        optimizer = torch.optim.SGD((x,y), lr = 0.1, momentum = args.momentum, maximize=True)  

    num_epochs = 100
    x_vals = []
    y_vals = []
    x_vals.append(x.item())
    y_vals.append(y.item())
    #optimizing loop
    for i in range(num_epochs): 
        
        loss = func(x,y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        x_vals.append(x.item())
        y_vals.append(y.item())

    print(f"final loss after {num_epochs} epochs:{loss.item()}\n x:{x.item()}, y:{y.item()}")

    # range of values to plot
    x_min, x_max = -2, 8
    y_min, y_max = -8, 4

    # resolution of the grid
    n_points = 400

    x = np.linspace(x_min, x_max, n_points)
    y = np.linspace(y_min, y_max, n_points)
    X, Y = np.meshgrid(x, y)          # shape: (n_points, n_points)

    Z = func(X, Y)                       # same shape – evaluated on the grid
    plt.figure(figsize=(6,5))

    # Filled contour (“heat map” style)
    levels = 30                       # number of contour lines (or pass explicit list)
    contourf = plt.contourf(X, Y, Z, levels=levels, cmap="viridis")
    plt.colorbar(contourf, label="f(x, y)")

    # Optionally add contour lines on top
    contour = plt.contour(X, Y, Z, levels=levels, colors="black", linewidths=0.5)
    plt.clabel(contour, inline=True, fontsize=8)

    plt.plot(x_vals, y_vals, color="white", lw=2, label="SGD path")
    plt.scatter(x_vals[0], y_vals[0], c="red", s=60, label="start")
    plt.scatter(x_vals[-1], y_vals[-1], c="yellow", edgecolors="k",
                s=80, marker="*", label="end")

    # axis labels, title
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend(loc="upper right")
    plt.title("Optimizing x and y on $f(x,y) = (x)^2 + (y)^2$")

    plt.tight_layout()
    plt.savefig(f"maximizing.png", dpi=300)

    return

if __name__ == "__main__": 
    
    main()