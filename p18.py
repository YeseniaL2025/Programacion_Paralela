import pyopencl as cl
import numpy as np
#import os  # Solo descomenta si necesitas seleccionar una plataforma específica

# Si tienes varias plataformas OpenCL y quieres elegir una, descomenta esta línea:
# os.environ['PYOPENCL_CTX'] = '0'

# Datos de entrada en el host (CPU)
a_host = np.array([0.1, 1.4, 2.3, 1.7])
a_host = a_host.astype(np.float32)

# Arreglo donde se guardará el resultado
res_host = np.zeros(4, dtype=np.float32)

# Crear un contexto y una cola de comandos (contexto: GPU o CPU seleccionada)
ctx = cl.create_some_context()
queue = cl.CommandQueue(ctx)

# Crear flags de memoria
mf = cl.mem_flags

# Crear buffer de solo lectura para el input y buffer de escritura para el resultado
a_dev = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=a_host)
res_dev = cl.Buffer(ctx, mf.WRITE_ONLY, a_host.nbytes)
