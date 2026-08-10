import os
import json
import subprocess
import tempfile
import traceback






def execute_python_code(params):
    """
    params 是 dict，包含:
      - code: str，要执行的 Python 代码
      - file_path: str，音频文件完整路径（会被注入到代码环境中）
    """
