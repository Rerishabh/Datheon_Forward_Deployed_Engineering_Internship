"""FastAPI application factory for the Autonomous Field Agent."""

from __future__ import annotations

import uuid
from typing import Annotated, Optional

from fastapi import Depends, FastAPI, HTTPException, status

from src.agent import AgentService, DeterministicLocalPlanner, Planner, ToolExecutor
from src.approvals import (
    ApprovalConflictError,
    ApprovalForbiddenError,
    ApprovalNotFoundError,
    ApprovalStore,
    PolicyEngine,
)
from src.audit import AuditLogger
from src.config import Settings, get_settings
from src.erp_crm import ERPCRMClient, InMemoryERPCRMClient
from src.models import (
    AgentRequest,
    AgentRole,
    AgentRunResponse,
    ApprovalDecision,
    ApprovalRequest,
    ApprovalStatus,
    AuditEvent,
    AuthContext,
    TokenRequest,
    TokenResponse,
)
from src.security import create_access_token, get_current_user, require_roles

_DEV_TOKEN_ENVIRONMENTS: frozenset[str] = frozenset({"development", "test"})


def create_app(
    *,
    settings: Optional[Settings] = None,
    erp_client: Optional[ERPCRMClient] = None,
    planner: Optional[Planner] = None,
    policy_engine: Optional[PolicyEngine] = None,
    approval_store: Optional[ApprovalStore] = None,
    audit_logger: Optional[AuditLogger] = None,
) -> FastAPI:
    """Create a FastAPI app with isolated, injectable dependencies."""
    app = FastAPI(
        title="Autonomous Field Agent for ERP/CRM Orchestration",
        version="0.5.0",
    )

    if settings is not None:
        app.dependency_overrides[get_settings] = lambda: settings

    resolved_erp: ERPCRMClient = erp_client or InMemoryERPCRMClient()
    resolved_planner: Planner = planner or DeterministicLocalPlanner()
    resolved_policy = policy_engine or PolicyEngine(
        financial_threshold=settings.APPROVAL_FINANCIAL_THRESHOLD
        if settings is not None
        else PolicyEngine()._financial_threshold
    )
    resolved_approvals = approval_store or ApprovalStore(
        resolved_policy,
        prevent_self_approval=settings.PREVENT_SELF_APPROVAL
        if settings is not None
        else True,
    )
    resolved_audit = audit_logger or AuditLogger()
    executor = ToolExecutor(resolved_erp)
    agent_service = AgentService(
        planner=resolved_planner,
        policy_engine=resolved_policy,
        approval_store=resolved_approvals,
        executor=executor,
        audit_logger=resolved_audit,
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/auth/token", response_model=TokenResponse)
    def issue_dev_token(
        request: TokenRequest,
        cfg: Annotated[Settings, Depends(get_settings)],
    ) -> TokenResponse:
        """Development/test-only token issuer; disabled in staging and production."""
        if cfg.ENVIRONMENT not in _DEV_TOKEN_ENVIRONMENTS:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Token issuance is disabled in this environment.",
            )
        token = create_access_token(
            user_id=request.user_id,
            email=request.email,
            tenant_id=request.tenant_id,
            role=request.role,
            departments=request.departments,
            settings=cfg,
        )
        return TokenResponse(
            access_token=token,
            token_type="bearer",
            expires_in=cfg.JWT_ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        )

    @app.post("/agent/run", response_model=AgentRunResponse)
    def run_agent(
        request: AgentRequest,
        user: Annotated[AuthContext, Depends(get_current_user)],
    ) -> AgentRunResponse:
        return agent_service.run(request, user)

    @app.get("/approvals", response_model=list[ApprovalRequest])
    def list_approvals(
        user: Annotated[AuthContext, Depends(get_current_user)],
    ) -> list[ApprovalRequest]:
        return resolved_approvals.list_approvals(user)

    @app.post("/approvals/{approval_id}/decision", response_model=ApprovalRequest)
    def decide_approval(
        approval_id: str,
        decision: ApprovalDecision,
        approver: Annotated[
            AuthContext,
            Depends(require_roles(AgentRole.SUPERVISOR, AgentRole.TENANT_ADMIN)),
        ],
    ) -> ApprovalRequest:
        corr_id = f"apr_corr_{uuid.uuid4().hex[:10]}"
        try:
            updated = resolved_approvals.decide_and_execute(
                approval_id,
                decision,
                approver,
                agent_service.execute_approved_call,
            )
            resolved_audit.log_event(
                tenant_id=approver.tenant_id,
                actor_id=approver.user_id,
                action=f"approval:{updated.tool_call.tool_name.value}",
                idempotency_key=updated.tool_call.idempotency_key,
                risk_level=updated.risk_level,
                policy_decision=decision.decision,
                approval_status=updated.status,
                execution_result="success"
                if updated.status == ApprovalStatus.EXECUTED
                else updated.status.value.lower(),
                correlation_id=corr_id,
                summary=f"Approval {approval_id} -> {updated.status.value}",
            )
            return updated
        except ApprovalNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Approval request not found.",
            ) from exc
        except ApprovalForbiddenError as exc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=str(exc),
            ) from exc
        except ApprovalConflictError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            ) from exc

    @app.get("/audit", response_model=list[AuditEvent])
    def get_audit_events(
        user: Annotated[
            AuthContext,
            Depends(require_roles(AgentRole.SUPERVISOR, AgentRole.TENANT_ADMIN)),
        ],
    ) -> list[AuditEvent]:
        return list(resolved_audit.get_events(user))

    return app


def _create_default_app() -> FastAPI:
    try:
        return create_app(settings=get_settings())
    except Exception:
        return create_app()


app = _create_default_app()
