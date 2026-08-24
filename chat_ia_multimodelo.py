"""
Ejemplo de chat interactivo por consola que puede cambiar de proveedor
de IA (Claude, Azure OpenAI, un gateway interno de la empresa, etc.)
sin cambiar la lógica principal del programa.

Todo corre localmente: lo único que sale de tu máquina es la petición
HTTPS hacia la API que elijas. Pensado para entornos corporativos con
restricciones de seguridad.

Requisitos:
    pip install anthropic openai python-dotenv

Variables de entorno esperadas (ponlas en un archivo .env local que
NO subas a git, o en las variables de entorno de tu sistema):
    ANTHROPIC_API_KEY
    AZURE_API_KEY
    AZURE_ENDPOINT
    INTERNO_API_KEY      (opcional, según tu proveedor interno)
    INTERNO_ENDPOINT

Variables opcionales si tu empresa filtra o inspecciona el tráfico
saliente (las respetan automáticamente los SDKs, no requieren cambios
de código):
    HTTP_PROXY / HTTPS_PROXY   -> proxy corporativo de salida
    REQUESTS_CA_BUNDLE / SSL_CERT_FILE -> certificado raíz de la
        empresa, necesario si hacen inspección TLS
"""

import os
from abc import ABC, abstractmethod

# Carga variables desde un archivo .env local (no se sube a git).
# Ideal para guardar API keys y endpoints sin tocar el código.
from dotenv import load_dotenv
load_dotenv()


# ---------------------------------------------------------------------
# 1. Interfaz común: todo proveedor debe saber "chatear" igual
# ---------------------------------------------------------------------
class ProveedorIA(ABC):
    @abstractmethod
    def chat(self, mensaje: str, historial: list) -> str:
        """Envía un mensaje y devuelve la respuesta en texto."""
        raise NotImplementedError


# ---------------------------------------------------------------------
# 2. Implementación para la API de Anthropic (Claude)
# ---------------------------------------------------------------------
class ProveedorAnthropic(ProveedorIA):
    def __init__(self, api_key: str, modelo: str = "claude-sonnet-5"):
        from anthropic import Anthropic
        self.client = Anthropic(api_key=api_key)
        self.modelo = modelo

    def chat(self, mensaje: str, historial: list) -> str:
        historial.append({"role": "user", "content": mensaje})
        respuesta = self.client.messages.create(
            model=self.modelo,
            max_tokens=1024,
            messages=historial,
        )
        texto = respuesta.content[0].text
        historial.append({"role": "assistant", "content": texto})
        return texto


# ---------------------------------------------------------------------
# 3. Implementación genérica para APIs "estilo OpenAI"
#    (sirve para OpenAI, Azure OpenAI y muchos gateways corporativos
#    que exponen ese mismo formato de API)
# ---------------------------------------------------------------------
class ProveedorEstiloOpenAI(ProveedorIA):
    def __init__(self, api_key: str, base_url: str, modelo: str):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.modelo = modelo

    def chat(self, mensaje: str, historial: list) -> str:
        historial.append({"role": "user", "content": mensaje})
        respuesta = self.client.chat.completions.create(
            model=self.modelo,
            messages=historial,
        )
        texto = respuesta.choices[0].message.content
        historial.append({"role": "assistant", "content": texto})
        return texto


# ---------------------------------------------------------------------
# 4. Registro de proveedores disponibles (aquí es donde "cambias
#    de modelo" — solo agregas o eliges una entrada de este diccionario)
# ---------------------------------------------------------------------
PROVEEDORES = {
    "claude": lambda: ProveedorAnthropic(
        api_key=os.environ["ANTHROPIC_API_KEY"],
    ),
    "azure": lambda: ProveedorEstiloOpenAI(
        api_key=os.environ["AZURE_API_KEY"],
        base_url=os.environ["AZURE_ENDPOINT"],
        modelo="gpt-4o",
    ),
    "interno": lambda: ProveedorEstiloOpenAI(
        api_key=os.environ.get("INTERNO_API_KEY", "no-necesaria"),
        base_url=os.environ["INTERNO_ENDPOINT"],
        modelo="modelo-corporativo-v1",
    ),
    "gemini": lambda: ProveedorEstiloOpenAI(
        api_key=os.environ["GEMINI_API_KEY"],
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        modelo="gemini-3.6-flash",
    ),
}


# ---------------------------------------------------------------------
# 5. Bucle de chat interactivo (como una conversación en consola)
# ---------------------------------------------------------------------
def main():
    print("Proveedores disponibles:", ", ".join(PROVEEDORES))
    nombre = input("¿Qué modelo quieres usar?: ").strip().lower()

    if nombre not in PROVEEDORES:
        print(f"'{nombre}' no está registrado en PROVEEDORES.")
        return

    proveedor = PROVEEDORES[nombre]()
    historial = []  # aquí se guarda el contexto de la conversación

    print("\nListo. Escribe 'salir' para terminar.\n")
    while True:
        mensaje = input("Tú: ")
        if mensaje.strip().lower() == "salir":
            break
        try:
            respuesta = proveedor.chat(mensaje, historial)
            print(f"IA: {respuesta}\n")
        except Exception as error:
            print(f"[Error al llamar al modelo: {error}]\n")


if __name__ == "__main__":
    main()
