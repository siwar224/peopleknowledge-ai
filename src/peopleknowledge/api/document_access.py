"""Resolve which indexed document versions an API request can search."""

from collections.abc import Iterable
from typing import Annotated

import yaml
from fastapi import Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter, ValidationError

from ..config import Settings, get_settings


EmploymentTypeId = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,63}$")]
EmploymentTypes = Annotated[list[EmploymentTypeId], Field(min_length=1)]


class AccessRule(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    version_id: Annotated[str, StringConstraints(pattern=r"^HR-\d{3}-v\S+$")]
    scope: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_:-]{0,63}$")]
    employment_types: EmploymentTypes | None = None
    sections: dict[Annotated[str, StringConstraints(min_length=1, max_length=80)], EmploymentTypes] = Field(default_factory=dict)


_rules = TypeAdapter(list[AccessRule])
DocumentAccess = dict[str, AccessRule]


def get_document_access(settings: Annotated[Settings, Depends(get_settings)]) -> DocumentAccess:
    """Read the policy for each request so subsequent searches see access changes."""
    try:
        rules = _rules.validate_python(
            yaml.safe_load(settings.access_matrix_path.read_text(encoding="utf-8"))
        )
    except (OSError, UnicodeError, ValidationError, yaml.YAMLError) as error:
        raise HTTPException(
            status_code=503, detail="Document access policy unavailable."
        ) from error
    access = {rule.version_id: rule for rule in rules}
    if len(access) != len(rules):
        raise HTTPException(status_code=503, detail="Document access policy unavailable.")
    return access


def accessible_versions(access: DocumentAccess, scopes: Iterable[str] = ()) -> frozenset[str]:
    granted = {"public", *scopes}
    return frozenset(version_id for version_id, rule in access.items() if rule.scope in granted)


def applicable_policy_scope(
    access: DocumentAccess, scopes: Iterable[str], employment_type: str | None,
) -> tuple[frozenset[str], dict[str, frozenset[str]]]:
    versions = frozenset(
        version for version in accessible_versions(access, scopes)
        if access[version].employment_types is None or employment_type in access[version].employment_types
    )
    exclusions = {
        version: frozenset(
            section for section, types in access[version].sections.items()
            if employment_type not in types
        )
        for version in versions if access[version].sections
    }
    return versions, exclusions
