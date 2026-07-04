#!/usr/bin/env python3
"""
Carga de configuración del pipeline desde archivos YAML.

Combina un YAML base con un perfil específico de dataset y construye un objeto
`PipelineConfig` listo para alimentar el pipeline de detección. El perfil
sobreescribe los valores del base, y los campos no reconocidos por
`PipelineConfig` se descartan de forma silenciosa.

Estructura:
    config/default.yaml  — parámetros compartidos (ground segmentation,
                           rechazo de paredes, DBSCAN)
    config/kitti.yaml    — sensor HDL-64E + parámetros de bordillo (SemanticKITTI)
    config/goose.yaml    — sensor Alpha Prime + parámetros de bordillo (GOOSE)

Uso:
    from pipeline_params import get_kitti_config, get_goose_config, load_config

    cfg = get_kitti_config()                  # KITTI defaults
    cfg = get_kitti_config(curb=True)         # KITTI con detección de bordillos
    cfg = get_goose_config(curb=True)         # GOOSE con detección de bordillos
    cfg = load_config("kitti.yaml")           # Carga directa (busca en config/)
"""

import yaml
from pathlib import Path
from lidar_pipeline_suite import PipelineConfig

CONFIG_DIR = Path(__file__).parent / "config"


def _load_yaml(path: Path) -> dict:
    """Carga un archivo YAML y devuelve un dict."""
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo de configuración: {path}")
    with open(path, 'r') as f:
        return yaml.safe_load(f) or {}


def load_config(
    profile_yaml: str,
    curb: bool = False,
    dbscan: bool = True,
    verbose: bool = False,
) -> PipelineConfig:
    """
    Carga configuración desde default.yaml + perfil específico.

    Si profile_yaml es un nombre sin ruta (ej. "kitti.yaml"), busca en config/.
    Si es una ruta absoluta o relativa, la usa directamente.

    Args:
        profile_yaml: Nombre o ruta al YAML del perfil
        curb: Activar detección de bordillos
        dbscan: Activar filtrado DBSCAN
        verbose: Activar logs

    Returns:
        PipelineConfig con parámetros combinados
    """
    # Resolver ruta del perfil.
    # Un nombre simple (sin separador de ruta, ej. "kitti.yaml") SIEMPRE se
    # busca en config/, para que un YAML homónimo en el directorio de trabajo
    # no lo eclipse. Solo se respeta una ruta explícita (absoluta o con
    # separador de directorio).
    p_path = Path(profile_yaml)
    if p_path.is_absolute() or (p_path.parent != Path('.')):
        full_path = p_path
    else:
        full_path = CONFIG_DIR / p_path

    # Cargar default + perfil (perfil sobreescribe default)
    params = _load_yaml(CONFIG_DIR / "default.yaml")
    params.update(_load_yaml(full_path))

    # Flags de ejecución
    params['enable_curb_detection'] = curb
    params['enable_cluster_filtering'] = dbscan
    params['verbose'] = verbose

    # Filtrar solo los campos que PipelineConfig acepta
    valid_fields = {f.name for f in PipelineConfig.__dataclass_fields__.values()}
    filtered = {k: v for k, v in params.items() if k in valid_fields}

    return PipelineConfig(**filtered)


def get_kitti_config(**kwargs) -> PipelineConfig:
    """Config optimizada para Velodyne HDL-64E + SemanticKITTI."""
    return load_config("kitti.yaml", **kwargs)


def get_goose_config(**kwargs) -> PipelineConfig:
    """Config para Velodyne Alpha Prime VLS-128 + GOOSE dataset."""
    return load_config("goose.yaml", **kwargs)
