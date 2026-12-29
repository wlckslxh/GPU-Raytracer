# BVH 노드 방문 빈도 기반 wide BVH 생성

이 저장소의 연구 구현은 예상 사용자 이동 경로에서 이진 BVH 노드 방문 빈도를 수집하고, Wald 또는 Ylitie 방식으로 BVH4/BVH8을 생성할 때 방문 빈도를 비용에 반영한다. 주요 구현은 `Src/BVH/Converters/`, `Src/CUDA/Raytracing/BVH2.h`, `Src/Renderer/Integrators/` 및 `Src/Args.cpp`에 있다.

Windows x64 Release 빌드에는 Visual Studio 2022 Build Tools, CUDA Toolkit 및 저장소의 `external/ktx`가 필요하다. `Pathtracer.sln`을 Release/x64로 빌드한다.

논문 실험의 다섯 glTF 장면과 JSON 설정은 `Data/models_0930/`에 별도로 배치해야 한다. 해당 장면 데이터와 실험 결과는 저장소에 포함되지 않는다. JSON에는 `camera_keyframes`가 필요하며, 비계측 위치 실험에는 `counter_camera_views`도 필요하다.

실험 스크립트는 PowerShell에서 관리자 권한으로 실행한다. 스크립트는 기본적으로 GPU 클럭을 고정하며 종료 시 복원한다. `-DryRun`으로 장면 설정과 카운터 캐시의 존재를 먼저 확인할 수 있고, 중단 후에는 `-Resume`으로 완료된 실행을 건너뛸 수 있다.

1. `RunFiveSceneCachedCounterLambdaSweep.ps1`: 대표 경로에서 카운터를 수집하고, 캐시를 재사용하여 Wald/Ylitie와 여러 λ의 FPS를 측정한다.
2. `RunFiveScenePathWindowNonCounterViewSweep.ps1`: 기존 캐시를 사용하여 별도 카메라 위치에서 λ=1 및 SA-only를 측정한다.
3. `RunFiveScenePathWindowNonCounterLambdaSweep.ps1`: 같은 별도 위치에서 나머지 λ를 측정하고 이전 λ=1 결과를 합친다.

세 스크립트는 위 순서로 실행한다. 기본 설정은 SBVH 입력, BVH8 출력, 200개 수집 위치, 16개 FPS 시선, 시선당 200 측정 프레임, 1 SPP, 최대 바운스 10이다. 실험 장면 JSON 경로와 GPU 클럭 값은 실행 환경에 맞게 스크립트의 매개변수 또는 장면 목록에서 확인한다.
