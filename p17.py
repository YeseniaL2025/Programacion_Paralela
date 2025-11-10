import pyopencl as cl

# Nombre del archivo de salida
output_file = "info_opencl.txt"

# Abrir el archivo en modo escritura
with open(output_file, "w", encoding="utf-8") as f:
    for platform in cl.get_platforms():
        f.write("Plataforma: %s\n" % platform.name)
        f.write("  Vendedor: %s\n" % platform.vendor)
        f.write("  Versión: %s\n" % platform.version)

        for device in platform.get_devices():
            f.write("  Dispositivo: %s\n" % device.name)
            f.write("    Velocidad máxima del reloj: %s MHz\n" % device.max_clock_frequency)
            f.write("    Unidades de cómputo: %s\n" % device.max_compute_units)
            f.write("    Memoria local: %s KB\n" % (device.local_mem_size / 1024))
            f.write("    Memoria global: %s GB\n" % round(device.global_mem_size / 1073741824.0, 2))
            f.write("\n")

print(f"Información guardada en el archivo '{output_file}'")