"""Stage 11: same-information benchmark tracks (STAGE11_PLAN.md).

Track A (controller-type information only): cf-stability (supplied), cf-MLP-jac (stage5), U-roll (stage1), IDM-type.
Track B (vehicle-aware): V-ft (stage6), cf-V-ft (cf-MLP-jac parent fine-tuned per follower vehicle, V-ft protocol, cf penalty kept),
IDM-veh (IDM per (type x follower vehicle)).
"""
