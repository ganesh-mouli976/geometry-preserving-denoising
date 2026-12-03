| noise | method | objective | parameters | tuning PSNR | tuning Dice (fixed T) | tuning R | grid edge |
|---|---|---|---|---|---|---|---|
| 3% | TV | psnr | c=0.354 | 43.54 | 0.800 | 0.977 | interior |
| 3% | TV | dice | c=0.707 | 42.52 | 0.803 | 0.956 | interior |
| 3% | TV | dicefix | c=0.707 | 42.52 | 0.803 | 0.956 | interior |
| 3% | TV | contrast | c=0.125 | 43.07 | 0.799 | 0.991 | interior |
| 3% | TGV | psnr | c=2, r=0.0625 | 43.60 | 0.799 | 0.989 | interior |
| 3% | TGV | dice | c=4, r=0.25 | 37.99 | 0.798 | 0.913 | interior |
| 3% | TGV | dicefix | c=0.5, r=2 | 43.28 | 0.802 | 0.968 | interior |
| 3% | TGV | contrast | c=0.5, r=0.125 | 43.17 | 0.799 | 0.994 | interior |
| 3% | NLM | psnr | h=0.707 | 43.78 | 0.799 | 0.999 | interior |
| 3% | NLM | dice | h=2 | 41.21 | 0.798 | 0.960 | interior |
| 3% | NLM | dicefix | h=0.0625 | 43.62 | 0.799 | 0.999 | h:low (hard bound) |
| 3% | NLM | contrast | h=0.0625 | 43.62 | 0.799 | 0.999 | h:low (hard bound) |
| 3% | Bilateral | psnr | c=1, sp=5.66 | 42.95 | 0.800 | 0.997 | interior |
| 3% | Bilateral | dice | c=8, sp=8 | 32.50 | 0.794 | 0.825 | sp:high (hard bound) |
| 3% | Bilateral | dicefix | c=2, sp=1.41 | 39.55 | 0.803 | 0.974 | interior |
| 3% | Bilateral | contrast | c=1, sp=5.66 | 42.95 | 0.800 | 0.997 | interior |
| 3% | Perona-Malik | psnr | c=2, n=2 | 43.64 | 0.798 | 0.988 | interior |
| 3% | Perona-Malik | dice | c=0.5, n=320 | 34.61 | 0.797 | 0.876 | interior |
| 3% | Perona-Malik | dicefix | c=16, n=1 | 37.96 | 0.801 | 0.893 | n:low (hard bound) |
| 3% | Perona-Malik | contrast | c=0.5, n=5 | 43.16 | 0.798 | 0.996 | interior |
| 3% | Gaussian | psnr | s=0.283 | 42.40 | 0.799 | 0.997 | interior |
| 3% | Gaussian | dice | s=0.283 | 42.40 | 0.799 | 0.997 | interior |
| 3% | Gaussian | dicefix | s=0.4 | 39.84 | 0.801 | 0.957 | interior |
| 3% | Gaussian | contrast | s=0.283 | 42.40 | 0.799 | 0.997 | interior |
| 9% | TV | psnr | c=0.5 | 35.23 | 0.797 | 0.911 | interior |
| 9% | TV | dice | c=1 | 33.53 | 0.796 | 0.822 | interior |
| 9% | TV | dicefix | c=0.5 | 35.23 | 0.797 | 0.911 | interior |
| 9% | TV | contrast | c=0.177 | 34.39 | 0.795 | 0.971 | interior |
| 9% | TGV | psnr | c=1, r=0.25 | 35.64 | 0.796 | 0.941 | interior |
| 9% | TGV | dice | c=4, r=0.125 | 34.33 | 0.793 | 0.873 | interior |
| 9% | TGV | dicefix | c=0.5, r=4 | 35.23 | 0.797 | 0.912 | interior |
| 9% | TGV | contrast | c=0.5, r=0.25 | 35.06 | 0.794 | 0.974 | interior |
| 9% | NLM | psnr | h=1 | 36.07 | 0.793 | 0.944 | interior |
| 9% | NLM | dice | h=1 | 36.07 | 0.793 | 0.944 | interior |
| 9% | NLM | dicefix | h=0.707 | 35.90 | 0.794 | 0.988 | interior |
| 9% | NLM | contrast | h=0.177 | 35.03 | 0.793 | 1.003 | interior |
| 9% | Bilateral | psnr | c=1, sp=5.66 | 34.04 | 0.794 | 0.984 | interior |
| 9% | Bilateral | dice | c=2, sp=5.66 | 33.02 | 0.792 | 0.910 | interior |
| 9% | Bilateral | dicefix | c=1, sp=8 | 33.92 | 0.795 | 0.984 | sp:high (hard bound) |
| 9% | Bilateral | contrast | c=1, sp=5.66 | 34.04 | 0.794 | 0.984 | interior |
| 9% | Perona-Malik | psnr | c=2, n=2 | 35.34 | 0.797 | 0.932 | interior |
| 9% | Perona-Malik | dice | c=0.5, n=40 | 33.37 | 0.795 | 0.865 | interior |
| 9% | Perona-Malik | dicefix | c=4, n=2 | 34.06 | 0.797 | 0.842 | interior |
| 9% | Perona-Malik | contrast | c=0.5, n=5 | 34.25 | 0.794 | 0.984 | interior |
| 9% | Gaussian | psnr | s=0.4 | 33.66 | 0.796 | 0.961 | interior |
| 9% | Gaussian | dice | s=0.566 | 30.36 | 0.791 | 0.848 | interior |
| 9% | Gaussian | dicefix | s=0.4 | 33.66 | 0.796 | 0.961 | interior |
| 9% | Gaussian | contrast | s=0.4 | 33.66 | 0.796 | 0.961 | interior |
| 15% | TV | psnr | c=0.5 | 31.52 | 0.792 | 0.878 | interior |
| 15% | TV | dice | c=1 | 30.13 | 0.782 | 0.745 | interior |
| 15% | TV | dicefix | c=0.5 | 31.52 | 0.792 | 0.878 | interior |
| 15% | TV | contrast | c=0.177 | 30.12 | 0.787 | 0.974 | interior |
| 15% | TGV | psnr | c=1, r=0.25 | 31.96 | 0.791 | 0.926 | interior |
| 15% | TGV | dice | c=1, r=4 | 30.12 | 0.782 | 0.747 | interior |
| 15% | TGV | dicefix | c=0.5, r=1 | 31.68 | 0.794 | 0.877 | interior |
| 15% | TGV | contrast | c=0.5, r=0.25 | 30.92 | 0.792 | 0.980 | interior |
| 15% | NLM | psnr | h=1 | 32.59 | 0.778 | 0.833 | interior |
| 15% | NLM | dice | h=0.707 | 32.24 | 0.785 | 0.940 | interior |
| 15% | NLM | dicefix | h=0.707 | 32.24 | 0.785 | 0.940 | interior |
| 15% | NLM | contrast | h=0.0625 | 30.74 | 0.782 | 1.015 | h:low (hard bound) |
| 15% | Bilateral | psnr | c=1, sp=2.83 | 29.79 | 0.779 | 0.941 | interior |
| 15% | Bilateral | dice | c=2, sp=5.66 | 28.69 | 0.764 | 0.794 | interior |
| 15% | Bilateral | dicefix | c=1, sp=8 | 29.48 | 0.786 | 0.959 | sp:high (hard bound) |
| 15% | Bilateral | contrast | c=1, sp=8 | 29.48 | 0.786 | 0.959 | sp:high (hard bound) |
| 15% | Perona-Malik | psnr | c=1, n=5 | 31.46 | 0.790 | 0.906 | interior |
| 15% | Perona-Malik | dice | c=0.25, n=80 | 30.64 | 0.781 | 0.850 | c:low (hard bound) |
| 15% | Perona-Malik | dicefix | c=4, n=1 | 31.25 | 0.793 | 0.907 | n:low (hard bound) |
| 15% | Perona-Malik | contrast | c=0.5, n=5 | 29.99 | 0.787 | 0.991 | interior |
| 15% | Gaussian | psnr | s=0.4 | 29.52 | 0.786 | 0.982 | interior |
| 15% | Gaussian | dice | s=1.13 | 23.12 | 0.734 | 0.572 | interior |
| 15% | Gaussian | dicefix | s=0.566 | 29.16 | 0.788 | 0.865 | interior |
| 15% | Gaussian | contrast | s=0.4 | 29.52 | 0.786 | 0.982 | interior |
| 20% | TV | psnr | c=0.5 | 29.43 | 0.784 | 0.806 | interior |
| 20% | TV | dice | c=1 | 28.27 | 0.773 | 0.646 | interior |
| 20% | TV | dicefix | c=0.5 | 29.43 | 0.784 | 0.806 | interior |
| 20% | TV | contrast | c=0.177 | 27.66 | 0.777 | 0.922 | interior |
| 20% | TGV | psnr | c=1, r=0.25 | 29.85 | 0.783 | 0.866 | interior |
| 20% | TGV | dice | c=4, r=0.125 | 29.29 | 0.775 | 0.738 | interior |
| 20% | TGV | dicefix | c=0.5, r=0.5 | 29.74 | 0.784 | 0.867 | interior |
| 20% | TGV | contrast | c=0.25, r=0.5 | 28.34 | 0.781 | 0.931 | interior |
| 20% | NLM | psnr | h=1 | 30.67 | 0.770 | 0.684 | interior |
| 20% | NLM | dice | h=0.5 | 29.47 | 0.776 | 0.891 | interior |
| 20% | NLM | dicefix | h=0.707 | 30.25 | 0.777 | 0.819 | interior |
| 20% | NLM | contrast | h=0.0625 | 28.35 | 0.770 | 0.941 | h:low (hard bound) |
| 20% | Bilateral | psnr | c=1, sp=1 | 27.45 | 0.758 | 0.748 | interior |
| 20% | Bilateral | dice | c=2, sp=1 | 26.07 | 0.714 | 0.475 | interior |
| 20% | Bilateral | dicefix | c=0.5, sp=2 | 26.51 | 0.770 | 0.931 | interior |
| 20% | Bilateral | contrast | c=0.5, sp=1 | 26.62 | 0.769 | 0.910 | interior |
| 20% | Perona-Malik | psnr | c=1, n=5 | 29.28 | 0.779 | 0.831 | interior |
| 20% | Perona-Malik | dice | c=0.25, n=80 | 28.52 | 0.769 | 0.732 | c:low (hard bound) |
| 20% | Perona-Malik | dicefix | c=4, n=1 | 29.06 | 0.786 | 0.858 | n:low (hard bound) |
| 20% | Perona-Malik | contrast | c=0.25, n=20 | 27.70 | 0.776 | 0.930 | c:low (hard bound) |
| 20% | Gaussian | psnr | s=0.566 | 27.97 | 0.782 | 0.833 | interior |
| 20% | Gaussian | dice | s=1.13 | 23.01 | 0.728 | 0.559 | interior |
| 20% | Gaussian | dicefix | s=0.566 | 27.97 | 0.782 | 0.833 | interior |
| 20% | Gaussian | contrast | s=0.4 | 27.03 | 0.776 | 0.940 | interior |
