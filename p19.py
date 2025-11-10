import pyopencl as cl
import numpy as np

# Tamaño de la matriz (n x n)
n = 8

# Creamos las matrices A y B con valores aleatorios o fijos
a = np.random.randint(1, 10, size=(n, n)).astype(np.float32)
b = np.random.randint(1, 10, size=(n, n)).astype(np.float32)
c = np.empty_like(a)

# Configuración de OpenCL
ctx = cl.create_some_context()
queue = cl.CommandQueue(ctx)

# Creamos los buffers
mf = cl.mem_flags
a_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=a)
b_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=b)
c_buf = cl.Buffer(ctx, mf.WRITE_ONLY, c.nbytes)

# Kernel de multiplicación de matrices
prg = cl.Program(ctx, """
__kernel void multiply(const unsigned int n,
                       __global float* A,
                       __global float* B,
                       __global float* C)
{
    int row = get_global_id(0);
    int col = get_global_id(1);
    float sum = 0.0f;

    for (int k = 0; k < n; k++)
        sum += A[row * n + k] * B[k * n + col];

    C[row * n + col] = sum;
}
""").build()

# Ejecutamos el kernel
prg.multiply(queue, (n, n), None,
             np.uint32(n),
             a_buf, b_buf, c_buf)

# Copiamos el resultado de vuelta a la CPU
cl.enqueue_copy(queue, c, c_buf)

# Mostramos los resultados
print("Matriz A")
print(a.reshape(n,n))

print("\nMatriz B")
print(b.reshape(n,n))

print("\nMatriz A*B")
print(c.reshape(n,n))
