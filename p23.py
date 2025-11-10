import numpy as np
import time

n = 128
a = np.random.randint(10, size=(n*n))
b = np.random.randint(10, size=(n*n))
c = np.zeros((n*n), dtype=np.float32)
a = a.astype(np.float32)
b = b.astype(np.float32)

def matmul(n, A, B, C):
    for i in range(n):
        for j in range(n):
            tmp = 0.0
            for k in range(n):
                tmp += A[i * n + k] * B[k * n + j]
            C[i * n + j] = tmp

start = time.process_time()
matmul(n, a, b, c)
end = time.process_time()
 
#print("Matriz A")
#print(a.reshape(n,n))

#print("\nMatriz B")
#print(b.reshape(n,n))

#print("\nMatriz A*B")
#print(c.reshape(n,n))

print(f"\nTiempo de ejecución: {end - start:.6f} segundos")
