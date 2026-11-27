"""Salida de referencia del estructurador para sim-2611 (apéndice A).

Es una respuesta correcta escrita a mano: sirve para probar la validación y el
pipeline sin llamar a un modelo. No se usa en el prompt.
"""

from typing import Any


def salida_referencia() -> dict[str, Any]:
    return {
        "historias": [
            {
                "historia_id": "HU-18",
                "titulo": "Recuperar contraseña",
                "segmentos": [
                    {"inicio": "00:00:42", "fin": "00:04:30"},
                    {"inicio": "00:09:05", "fin": "00:10:20"},
                ],
                "resumen": "El usuario recibe por correo un enlace para crear una contraseña.",
                "comportamiento_esperado": [
                    "El enlace vence a los 30 minutos",
                    "El enlace solo se puede usar una vez",
                    "Si el correo no existe se muestra el mismo mensaje de confirmación",
                    "El enlace se invalida si el usuario cambia la contraseña desde el perfil",
                ],
                "casos_de_prueba": [
                    {"descripcion": "Enlace usado dos veces muestra error", "minuto": "00:02:40"},
                    {"descripcion": "Enlace vencido muestra error", "minuto": "00:02:40"},
                    {"descripcion": "No revelar si el correo existe", "minuto": "00:03:50"},
                    {
                        "descripcion": "Enlace inválido tras cambiar la contraseña desde el perfil",
                        "minuto": "00:09:05",
                    },
                ],
                "casos_borde": ["Correo no registrado"],
                "preguntas_abiertas": [],
                "capturas_clave": ["frames/sim-2611/0105.png", "frames/sim-2611/0220.png"],
                "confianza_id": 0.9,
                "motivo_confianza": "El ID se dice y se ve; la vuelta en 09:05 es explícita.",
            },
            {
                "historia_id": "HU-20",
                "titulo": "Login con Google",
                "segmentos": [{"inicio": "00:04:30", "fin": "00:09:05"}],
                "resumen": "Botón de inicio de sesión con Google y vinculación de cuentas.",
                "comportamiento_esperado": [
                    "Si el correo ya existe con contraseña, se vinculan pidiendo la contraseña",
                    "Si cancela en Google vuelve al login sin error",
                ],
                "casos_de_prueba": [
                    {"descripcion": "Vincular cuenta existente", "minuto": "00:06:02"},
                    {"descripcion": "Cancelar el consentimiento de Google", "minuto": "00:07:10"},
                ],
                "casos_borde": ["Cancelar el consentimiento de Google"],
                "preguntas_abiertas": [
                    "¿Se permiten cuentas de Google Workspace de otras empresas?"
                ],
                "capturas_clave": [
                    "frames/sim-2611/0450.png",
                    "frames/sim-2611/0505.png",
                    "frames/sim-2611/0630.png",
                ],
                "confianza_id": 0.95,
                "motivo_confianza": "Se anuncia la veinte y HU-20 está en pantalla.",
            },
            {
                "historia_id": "HU-21",
                "titulo": "Exportar reporte de ventas a CSV",
                "segmentos": [{"inicio": "00:10:20", "fin": "00:15:20"}],
                "resumen": "Exportación del reporte de ventas filtrado a CSV.",
                "comportamiento_esperado": [
                    "Exporta solo lo filtrado",
                    "Hasta 50.000 filas; si son más, se envía por correo",
                    "Archivo en UTF-8 con BOM",
                ],
                "casos_de_prueba": [
                    {"descripcion": "Respeta los filtros", "minuto": "00:11:58"},
                    {"descripcion": "49.999, 50.000 y 50.001 filas", "minuto": "00:13:50"},
                    {"descripcion": "Tildes en Excel (UTF-8 con BOM)", "minuto": "00:14:35"},
                ],
                "casos_borde": ["Exactamente 50.000 filas"],
                "preguntas_abiertas": [],
                "capturas_clave": ["frames/sim-2611/1030.png", "frames/sim-2611/1310.png"],
                "confianza_id": 0.95,
                "motivo_confianza": "El ID se dice y se ve en pantalla.",
            },
        ],
        "sin_asignar": [
            {
                "inicio": "00:15:20",
                "fin": "00:16:20",
                "motivo": "Mensajes de error más claros; nadie supo a qué historia aplica.",
            }
        ],
    }
