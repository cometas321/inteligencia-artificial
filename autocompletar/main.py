import tkinter as tk
import json

# Creamos la ventana principal
ventana = tk.Tk()
ventana.title("Mi App - Autocompletado")
ventana.geometry("600x400")

################################
# funciones de la app
#################################
def buscar_sugerencia(event):
    texto = campo_escritura.get().lower()
    
    # Limpiar el área de visualización antes de mostrar nuevos resultados
    area_visualizacion.delete(1.0, tk.END)

    if texto:
        with open('sugerencias.json', 'r', encoding='utf-8') as f:
            data = json.load(f)
            sugerencias = data.get("sugerencias", [])
            
            # Buscar sugerencias que contengan el texto
            resultados = [s for s in sugerencias if texto in s.lower()]
            
            if resultados:
                for i, resultado in enumerate(resultados[:20], 1):  # Máximo 10 resultados
                    area_visualizacion.insert(tk.END, f"{i}. {resultado}\n")
            else:
                area_visualizacion.insert(tk.END, f"No se encontraron sugerencias para '{texto}'\n")





################################################

# Función para salir de la ventana
def salir():
    ventana.quit()
    ventana.destroy()

frame_principal = tk.Frame(ventana)  # Creamos los apartados de la aplicación
frame_principal.pack(fill="both", expand=True, padx=20, pady=20)

frame_escritura = tk.LabelFrame(frame_principal, text="Área de Escritura", font=("Arial", 12, "bold")) # Área de escritura
frame_escritura.pack(fill="x", pady=10)

label_escritura = tk.Label(frame_escritura, text="Escribe aquí:", font=("Arial", 10)) # Etiqueta para el área de escritura
label_escritura.pack(anchor="w", padx=5, pady=(5, 0))

campo_escritura = tk.Entry(frame_escritura, font=("Arial", 12)) # Campo de escritura
campo_escritura.pack(fill="x", pady=5, padx=5)
campo_escritura.bind("<KeyRelease>", buscar_sugerencia)

frame_visualizacion = tk.LabelFrame(frame_principal, text="Sugerencias", font=("Arial", 12, "bold")) # Área de visualización de sugerencias
frame_visualizacion.pack(fill="both", expand=True)

area_visualizacion = tk.Text(frame_visualizacion, font=("Arial", 11), wrap="word", height=15)
area_visualizacion.pack(fill="both", expand=True, padx=5, pady=5)

scrollbar = tk.Scrollbar(area_visualizacion)
scrollbar.pack(side="right", fill="y")
area_visualizacion.config(yscrollcommand=scrollbar.set)
scrollbar.config(command=area_visualizacion.yview)
# Ejecutamos la aplicación
ventana.mainloop()