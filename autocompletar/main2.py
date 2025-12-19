import tkinter as tk
import json

# Creamos la ventana principal
ventana = tk.Tk()
ventana.title("Mi App - Autocompletado")
ventana.geometry("600x400")

################################
# funciones de la app
#################################

def buscar_sugerencia():
    texto = campo_escritura.get().lower()
    area_visualizacion.delete(1.0, tk.END)

    if texto:
        with open('sugerencias.json', 'r', encoding='utf-8') as f:
            data = json.load(f)
            sugerencias = data.get("sugerencias", [])
        palabras = texto.split()

        resultados = []
        for sugerencia in sugerencias:
            sugerencia_lower = sugerencia.lower()
            if all(palabra in sugerencia_lower for palabra in palabras):
                resultados.append(sugerencia)
        
        if resultados:
            for i, resultado in enumerate(resultados[:20], 1):  # máximo 20 resultados
                area_visualizacion.insert(tk.END, f"{i}. {resultado}\n")
        else:
            area_visualizacion.insert(tk.END, f"No se encontraron sugerencias para '{texto}'\n")
    else:
        area_visualizacion.insert(tk.END, "Escribe algo para comenzar...\n")


# Esta función se usa para retrasar un poco la búsqueda después de cada tecla
def buscar_sugerencia_delay(event):
    ventana.after(10, buscar_sugerencia)

################################################

# Función para salir de la ventana
def salir():
    ventana.quit()
    ventana.destroy()

# Interfaz gráfica
frame_principal = tk.Frame(ventana)
frame_principal.pack(fill="both", expand=True, padx=20, pady=20)

frame_escritura = tk.LabelFrame(frame_principal, text="Área de Escritura", font=("Arial", 12, "bold"))
frame_escritura.pack(fill="x", pady=10)

label_escritura = tk.Label(frame_escritura, text="Escribe aquí:", font=("Arial", 10))
label_escritura.pack(anchor="w", padx=5, pady=(5, 0))

campo_escritura = tk.Entry(frame_escritura, font=("Arial", 12))
campo_escritura.pack(fill="x", pady=5, padx=5)

# 🔹 Aquí está el cambio importante
campo_escritura.bind("<KeyRelease>", buscar_sugerencia_delay)

frame_visualizacion = tk.LabelFrame(frame_principal, text="Sugerencias", font=("Arial", 12, "bold"))
frame_visualizacion.pack(fill="both", expand=True)

area_visualizacion = tk.Text(frame_visualizacion, font=("Arial", 11), wrap="word", height=15)
area_visualizacion.pack(fill="both", expand=True, padx=5, pady=5)

scrollbar = tk.Scrollbar(area_visualizacion)
scrollbar.pack(side="right", fill="y")
area_visualizacion.config(yscrollcommand=scrollbar.set)
scrollbar.config(command=area_visualizacion.yview)

# Ejecutamos la aplicación
ventana.mainloop()
