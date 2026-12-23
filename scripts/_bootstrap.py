"""scripts/ 에서 src/ 패키지를 불러오기 위한 경로 설정."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
