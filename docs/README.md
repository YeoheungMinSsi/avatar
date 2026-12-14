# 작업별 기록

[프로젝트 개요 및 실행 방법](../README.md) · [작성 규칙](../AGENTS.md) · [전체 기록](changes/)

## 2026-12-14

- [Git 업로드 제외 범위](changes/2026-12-14_gitignore.md)

- [문서 관리 규칙과 실행 안내](changes/2026-12-14_documentation.md)
- [캐릭터 98점 라벨 변환·학습과 이전 가중치 비교](changes/2026-12-14_character_landmark_98.md)
- [표정에 따라 얼굴을 움직이는 삼각형 메시와 합성 검증](changes/2026-12-14_avatar_mesh.md)
- [눈·입·회전의 문제 진단과 학습 방법 비교](changes/2026-12-14_expression_methods.md)
- [1단계 · 사람 표정과 머리 자세 분리](changes/2026-12-14_motion_controls.md)
- [2단계 · 캐릭터 98점 블렌드셰이프](changes/2026-12-14_blendshapes.md)
- [3단계 · 2.5D 회전과 전체 비교 검증](changes/2026-12-14_depth_layers.md)
- [4단계 · 동일 디자인의 눈·입 표정 쌍](changes/2026-12-14_expression_pairs.md)
- [5단계 · 눈꺼풀과 입술의 이동량 학습](changes/2026-12-14_expression_mlp.md)
- [6단계 · 눈과 입의 획 마스크 학습](changes/2026-12-14_expression_ink.md)
- [7단계 · 조건부 GAN 효과 비교](changes/2026-12-14_expression_gan.md)
- [8단계 · 경량화와 웹캠 합성 연결](changes/2026-12-14_expression_runtime.md)
- [9단계 · 치아 분류와 입술에 따른 노출](changes/2026-12-14_teeth_motion.md)
- [10단계 · 얼굴 추적과 짧은 누락 처리](changes/2026-12-14_tracking_hold.md)
- [11단계 · 일반 등급 상어 이빨 자료 검수](changes/2026-12-14_shark_collection.md)
- [12단계 · 표정 미세 떨림과 반응 속도](changes/2026-12-14_adaptive_motion.md)
- [13단계 · 큰 회전에서 얼굴 변형 중지](changes/2026-12-14_pose_guard.md)
- [14단계 · 웹캠과 캐릭터 선택 데스크톱 앱](changes/2026-12-14_desktop_app.md)
- [15단계 · 앱 종료와 웹캠 중지, 추적 안내 수정](changes/2026-12-14_app_lifecycle.md)
- [캐릭터 얼굴·머리·입 분할 구조 비교 및 추가 학습](changes/2026-12-14_segmentation_tuning.md)
- [눈썹·눈·홍채 경계 학습과 분할 성능 비교](changes/2026-12-14_eye_segmentation.md)
- [캐릭터 이미지 선택과 HEIC·AVIF·GIF 등 입력 형식 확장](changes/2026-12-14_character_image_formats.md)
- [상위 프로젝트의 avatar 하위 저장소 연결](changes/2026-12-14_avatar_submodule.md)

12월 10일부터 12일까지의 이전 기록은 [changes 폴더](changes/)에 보존했습니다.

## 후속 작업 메모

- [x] **15단계 · 프로그램 안정화** — 종료 시 카메라 시작 취소, 캐릭터 분석 중 웹캠 중지, 합성 화면과 안내 일치, 상위 Git 저장소 연결을 반영했습니다.
- [ ] **16단계 · 실제 웹캠 품질 검증** — Windows와 macOS에서 안경 착용, 손으로 얼굴 가리기, 어두운 조명과 역광, 빠른 이동과 고개 회전, 눈 깜빡임과 발화를 확인합니다. 컬러·흑백 그림, 작은 얼굴, 다인 이미지, 치아 모양이 다른 그림을 바꿔 가며 추적 복귀와 눈·입 정렬을 점검합니다.
- [ ] **17단계 · 장시간 실행 검증** — 웹캠을 30분 이상 실행하면서 시작 직후와 5분 간격의 메모리, GPU 사용량과 메모리, FPS, 프레임 처리 시간을 기록합니다. 캐릭터 변경과 중지·재시작을 반복하고 종료 후 카메라 해제와 메모리 회수를 확인합니다.
- **모델 추가 경량화는 추후 진행합니다.** 8단계의 기존 모델과 가중치를 유지했습니다. 실제 웹캠에서 지연 시간과 메모리 사용량을 먼저 측정하고, 표정 품질과 비교한 뒤 경량화 범위를 정합니다.
