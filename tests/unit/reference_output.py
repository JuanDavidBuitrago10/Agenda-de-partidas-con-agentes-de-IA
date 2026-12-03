"""Salida de referencia del estructurador para sim-2611 (apéndice A).

Es una respuesta correcta escrita a mano: sirve para probar la validación y el
pipeline sin llamar a un modelo. No se usa en el prompt.
"""

from typing import Any


def reference_output() -> dict[str, Any]:
    return {
        "stories": [
            {
                "story_id": "HU-18",
                "title": "Recuperar contraseña",
                "segments": [
                    {"start": "00:00:42", "end": "00:04:30"},
                    {"start": "00:09:05", "end": "00:10:20"},
                ],
                "summary": "El usuario recibe por correo un enlace para crear una contraseña.",
                "expected_behavior": [
                    "El enlace vence a los 30 minutos",
                    "El enlace solo se puede usar una vez",
                    "Si el correo no existe se muestra el mismo mensaje de confirmación",
                    "El enlace se invalida si el usuario cambia la contraseña desde el perfil",
                ],
                "test_cases": [
                    {"description": "Enlace usado dos veces muestra error", "minute": "00:02:40"},
                    {"description": "Enlace vencido muestra error", "minute": "00:02:40"},
                    {"description": "No revelar si el correo existe", "minute": "00:03:50"},
                    {
                        "description": "Enlace inválido tras cambiar la contraseña desde el perfil",
                        "minute": "00:09:05",
                    },
                ],
                "edge_cases": ["Correo no registrado"],
                "open_questions": [],
                "key_screenshots": ["frames/sim-2611/0105.png", "frames/sim-2611/0220.png"],
                "id_confidence": 0.9,
                "confidence_reason": "El ID se dice y se ve; la vuelta en 09:05 es explícita.",
            },
            {
                "story_id": "HU-20",
                "title": "Login con Google",
                "segments": [{"start": "00:04:30", "end": "00:09:05"}],
                "summary": "Botón de inicio de sesión con Google y vinculación de cuentas.",
                "expected_behavior": [
                    "Si el correo ya existe con contraseña, se vinculan pidiendo la contraseña",
                    "Si cancela en Google vuelve al login sin error",
                ],
                "test_cases": [
                    {"description": "Vincular cuenta existente", "minute": "00:06:02"},
                    {"description": "Cancelar el consentimiento de Google", "minute": "00:07:10"},
                ],
                "edge_cases": ["Cancelar el consentimiento de Google"],
                "open_questions": ["¿Se permiten cuentas de Google Workspace de otras empresas?"],
                "key_screenshots": [
                    "frames/sim-2611/0450.png",
                    "frames/sim-2611/0505.png",
                    "frames/sim-2611/0630.png",
                ],
                "id_confidence": 0.95,
                "confidence_reason": "Se anuncia la veinte y HU-20 está en pantalla.",
            },
            {
                "story_id": "HU-21",
                "title": "Exportar reporte de ventas a CSV",
                "segments": [{"start": "00:10:20", "end": "00:15:20"}],
                "summary": "Exportación del reporte de ventas filtrado a CSV.",
                "expected_behavior": [
                    "Exporta solo lo filtrado",
                    "Hasta 50.000 filas; si son más, se envía por correo",
                    "Archivo en UTF-8 con BOM",
                ],
                "test_cases": [
                    {"description": "Respeta los filtros", "minute": "00:11:58"},
                    {"description": "49.999, 50.000 y 50.001 filas", "minute": "00:13:50"},
                    {"description": "Tildes en Excel (UTF-8 con BOM)", "minute": "00:14:35"},
                ],
                "edge_cases": ["Exactamente 50.000 filas"],
                "open_questions": [],
                "key_screenshots": ["frames/sim-2611/1030.png", "frames/sim-2611/1310.png"],
                "id_confidence": 0.95,
                "confidence_reason": "El ID se dice y se ve en pantalla.",
            },
        ],
        "unassigned": [
            {
                "start": "00:15:20",
                "end": "00:16:20",
                "reason": "Mensajes de error más claros; nadie supo a qué historia aplica.",
            }
        ],
    }
