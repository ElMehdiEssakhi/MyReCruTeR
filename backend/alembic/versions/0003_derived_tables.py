"""Derived profile tables: profiles, experiences, education, skills, chunks.

A parse is normalised deterministically (no LLM) into queryable tables. Every
row carries ``normalizer_version``. All rows cascade from ``profiles``, which
cascades from ``parses`` (itself cascading from ``documents``), so deleting a
document removes every derivative row.

The unused ``embeddings`` table is replaced by ``chunks``; chunks store their
text now and receive a vector later, from a separate embedding job.

Revision ID: 0003_derived_tables
Revises: 0002_one_row_per_document
Create Date: 2026-12-13
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

revision: str = "0003_derived_tables"
down_revision: Union[str, None] = "0002_one_row_per_document"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

EMBEDDING_DIMENSIONS = 768

_DEGREE_LEVELS = "('bac','bac+2','bac+3','bac+5','phd','unknown')"
_EXPERIENCE_KINDS = "('internship','fulltime','alternance','unknown')"
_DATE_PRECISIONS = "('month','year','unknown')"
_CHUNK_KINDS = "('summary','experience','education','skills')"

# Lowercase, unaccented phrases. The normaliser matches whole phrases inside
# the normalised degree text and keeps the highest-priority match.
_DEGREE_MAP = [
    ("baccalaureat", "bac", 10),
    ("bac", "bac", 5),
    ("dut", "bac+2", 40),
    ("bts", "bac+2", 40),
    ("deug", "bac+2", 40),
    ("technicien specialise", "bac+2", 35),
    ("classe preparatoire", "bac+2", 35),
    ("licence", "bac+3", 50),
    ("licence professionnelle", "bac+3", 55),
    ("bachelor", "bac+3", 50),
    ("master", "bac+5", 60),
    ("mastere", "bac+5", 60),
    ("mba", "bac+5", 60),
    ("dea", "bac+5", 60),
    ("dess", "bac+5", 60),
    ("cycle ingenieur", "bac+5", 70),
    ("ingenieur d etat", "bac+5", 75),
    ("diplome d ingenieur", "bac+5", 80),
    ("diplome d ingenieur d etat", "bac+5", 85),
    ("doctorat", "phd", 90),
    ("these de doctorat", "phd", 95),
    ("phd", "phd", 90),
]

# Canonical label, aliases. Matching is exact on the normalised value
# (lowercase, unaccented, whitespace collapsed).
_SKILLS = [
    ("Python", ["python3", "py"]),
    ("Java", []),
    ("JavaScript", ["js", "es6", "ecmascript"]),
    ("TypeScript", ["ts"]),
    ("C", []),
    ("C++", ["cpp"]),
    ("C#", ["csharp"]),
    ("PHP", []),
    ("Ruby", []),
    ("Go", ["golang"]),
    ("Rust", []),
    ("Kotlin", []),
    ("Swift", []),
    ("R", []),
    ("SQL", []),
    ("PostgreSQL", ["postgres", "psql"]),
    ("MySQL", []),
    ("SQLite", []),
    ("MongoDB", ["mongo"]),
    ("Redis", []),
    ("Oracle Database", ["oracle"]),
    ("Elasticsearch", []),
    ("React", ["reactjs", "react.js"]),
    ("Angular", ["angularjs"]),
    ("Vue.js", ["vue", "vuejs"]),
    ("Node.js", ["node", "nodejs"]),
    ("Next.js", ["nextjs"]),
    ("Django", []),
    ("Flask", []),
    ("FastAPI", ["fast api"]),
    ("Spring Boot", ["springboot", "spring"]),
    ("Laravel", []),
    (".NET", ["dotnet", "asp.net"]),
    ("Docker", []),
    ("Kubernetes", ["k8s"]),
    ("Linux", []),
    ("Git", []),
    ("GitHub Actions", ["github actions", "gha"]),
    ("AWS", ["amazon web services"]),
    ("Azure", []),
    ("Google Cloud", ["gcp", "google cloud platform"]),
    ("Machine Learning", ["ml"]),
    ("Deep Learning", ["dl"]),
    ("NLP", ["natural language processing"]),
    ("LLM", ["large language models", "llms"]),
    ("LangChain", []),
    ("PyTorch", []),
    ("TensorFlow", ["tf"]),
    ("scikit-learn", ["sklearn", "scikit learn"]),
    ("Pandas", []),
    ("NumPy", []),
    ("Power BI", ["powerbi"]),
    ("Tableau", []),
    ("Excel", ["microsoft excel"]),
    ("HTML/CSS", ["html", "css"]),
    ("REST API", ["rest", "restful"]),
    ("GraphQL", []),
    ("Apache Airflow", ["airflow"]),
    ("Apache Spark", ["spark", "pyspark"]),
    ("Kafka", ["apache kafka"]),
    ("Terraform", []),
    ("Jenkins", []),
    ("Figma", []),
    ("Jira", []),
]


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")

    op.create_table(
        "profiles",
        sa.Column(
            "parse_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("parses.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column(
            "document_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("full_name", sa.Text(), nullable=False, server_default=sa.text("''")),
        sa.Column(
            "name_search", sa.Text(), nullable=False, server_default=sa.text("''")
        ),
        sa.Column("email", sa.Text()),
        sa.Column("phone_e164", sa.Text()),
        sa.Column("city_norm", sa.Text()),
        sa.Column("country_iso", sa.String(length=2)),
        sa.Column(
            "country_inferred",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column("linkedin_url", sa.Text()),
        sa.Column("github_url", sa.Text()),
        sa.Column(
            "exp_months_total",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column(
            "exp_months_internship",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column(
            "exp_months_fulltime",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column("last_end_date", sa.Date()),
        sa.Column("availability_date", sa.Date()),
        sa.Column(
            "is_currently_employed",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column("gap_months_max", sa.Integer()),
        sa.Column("gaps", postgresql.JSONB()),
        sa.Column(
            "quality",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column("normalizer_version", sa.String(length=16), nullable=False),
    )
    op.create_index("ix_profiles_document", "profiles", ["document_id"])
    op.create_index("ix_profiles_email", "profiles", ["email"])
    op.create_index("ix_profiles_phone", "profiles", ["phone_e164"])
    op.create_index(
        "ix_profiles_country_city", "profiles", ["country_iso", "city_norm"]
    )
    op.create_index(
        "ix_profiles_name_trgm",
        "profiles",
        ["name_search"],
        postgresql_using="gin",
        postgresql_ops={"name_search": "gin_trgm_ops"},
    )

    op.create_table(
        "profile_experiences",
        sa.Column(
            "parse_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("profiles.parse_id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("position", sa.Integer(), primary_key=True),
        sa.Column(
            "title_raw", sa.Text(), nullable=False, server_default=sa.text("''")
        ),
        sa.Column(
            "title_norm", sa.Text(), nullable=False, server_default=sa.text("''")
        ),
        sa.Column(
            "company_raw", sa.Text(), nullable=False, server_default=sa.text("''")
        ),
        sa.Column(
            "company_norm", sa.Text(), nullable=False, server_default=sa.text("''")
        ),
        sa.Column("start_date", sa.Date()),
        sa.Column("end_date", sa.Date()),
        sa.Column(
            "date_precision",
            sa.String(length=8),
            nullable=False,
            server_default=sa.text("'unknown'"),
        ),
        sa.Column(
            "is_current", sa.Boolean(), nullable=False, server_default=sa.text("false")
        ),
        sa.Column(
            "kind",
            sa.String(length=16),
            nullable=False,
            server_default=sa.text("'unknown'"),
        ),
        sa.Column("kind_rule", sa.Text()),
        sa.Column(
            "months", sa.Integer(), nullable=False, server_default=sa.text("0")
        ),
        sa.Column(
            "bullets",
            postgresql.ARRAY(sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::text[]"),
        ),
        sa.Column("normalizer_version", sa.String(length=16), nullable=False),
        sa.CheckConstraint(
            f"date_precision IN {_DATE_PRECISIONS}",
            name="ck_profile_experiences_precision",
        ),
        sa.CheckConstraint(
            f"kind IN {_EXPERIENCE_KINDS}",
            name="ck_profile_experiences_kind",
        ),
    )
    op.create_index(
        "ix_profile_experiences_kind", "profile_experiences", ["kind"]
    )

    op.create_table(
        "profile_education",
        sa.Column(
            "parse_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("profiles.parse_id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("position", sa.Integer(), primary_key=True),
        sa.Column(
            "degree_raw", sa.Text(), nullable=False, server_default=sa.text("''")
        ),
        sa.Column(
            "degree_level",
            sa.String(length=8),
            nullable=False,
            server_default=sa.text("'unknown'"),
        ),
        sa.Column("field", sa.Text(), nullable=False, server_default=sa.text("''")),
        sa.Column(
            "institution_norm",
            sa.Text(),
            nullable=False,
            server_default=sa.text("''"),
        ),
        sa.Column("start_year", sa.Integer()),
        sa.Column("end_year", sa.Integer()),
        sa.Column("normalizer_version", sa.String(length=16), nullable=False),
        sa.CheckConstraint(
            f"degree_level IN {_DEGREE_LEVELS}",
            name="ck_profile_education_level",
        ),
    )
    op.create_index(
        "ix_profile_education_level", "profile_education", ["degree_level"]
    )

    op.create_table(
        "education_degree_map",
        sa.Column("alias", sa.Text(), primary_key=True),
        sa.Column("degree_level", sa.String(length=8), nullable=False),
        sa.Column(
            "priority", sa.Integer(), nullable=False, server_default=sa.text("0")
        ),
        sa.CheckConstraint(
            f"degree_level IN {_DEGREE_LEVELS}",
            name="ck_education_degree_map_level",
        ),
    )
    op.bulk_insert(
        sa.table(
            "education_degree_map",
            sa.column("alias", sa.Text()),
            sa.column("degree_level", sa.String()),
            sa.column("priority", sa.Integer()),
        ),
        [
            {"alias": alias, "degree_level": level, "priority": priority}
            for alias, level, priority in _DEGREE_MAP
        ],
    )

    op.create_table(
        "skills",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("canonical", sa.Text(), nullable=False),
        sa.Column(
            "aliases",
            postgresql.ARRAY(sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::text[]"),
        ),
        sa.UniqueConstraint("canonical", name="uq_skills_canonical"),
    )
    op.bulk_insert(
        sa.table(
            "skills",
            sa.column("canonical", sa.Text()),
            sa.column("aliases", postgresql.ARRAY(sa.Text())),
        ),
        [
            {"canonical": canonical, "aliases": aliases}
            for canonical, aliases in _SKILLS
        ],
    )

    op.create_table(
        "profile_skills",
        sa.Column(
            "parse_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("profiles.parse_id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column(
            "skill_id",
            sa.Integer(),
            sa.ForeignKey("skills.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("normalizer_version", sa.String(length=16), nullable=False),
    )
    op.create_index("ix_profile_skills_skill", "profile_skills", ["skill_id"])

    op.create_table(
        "skill_review",
        sa.Column(
            "parse_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("profiles.parse_id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("raw", sa.Text(), primary_key=True),
        sa.Column("normalizer_version", sa.String(length=16), nullable=False),
    )

    op.create_table(
        "profile_languages",
        sa.Column(
            "parse_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("profiles.parse_id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("position", sa.Integer(), primary_key=True),
        sa.Column("lang_iso", sa.String(length=2)),
        sa.Column("cefr", sa.String(length=2)),
        sa.Column("level_raw", sa.Text(), nullable=False, server_default=sa.text("''")),
        sa.Column("normalizer_version", sa.String(length=16), nullable=False),
        sa.CheckConstraint(
            "cefr IS NULL OR cefr IN ('A1','A2','B1','B2','C1','C2')",
            name="ck_profile_languages_cefr",
        ),
    )
    op.create_index(
        "ix_profile_languages_iso", "profile_languages", ["lang_iso", "cefr"]
    )

    op.create_table(
        "chunks",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "parse_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("profiles.parse_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("kind", sa.String(length=16), nullable=False),
        sa.Column("source_ref", sa.Text(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("text_hash", sa.String(length=64), nullable=False),
        sa.Column("embedding", Vector(EMBEDDING_DIMENSIONS)),
        sa.Column("model_name", sa.String(length=255)),
        sa.Column("embedded_at", sa.DateTime(timezone=True)),
        sa.Column("normalizer_version", sa.String(length=16), nullable=False),
        sa.CheckConstraint(
            f"kind IN {_CHUNK_KINDS}",
            name="ck_chunks_kind",
        ),
        sa.UniqueConstraint(
            "parse_id", "kind", "source_ref", name="uq_chunks_parse_kind_ref"
        ),
    )
    op.create_index("ix_chunks_parse", "chunks", ["parse_id"])
    op.create_index("ix_chunks_kind", "chunks", ["kind"])

    # Superseded by chunks (text now, vector later).
    op.drop_table("embeddings")


def downgrade() -> None:
    op.create_table(
        "embeddings",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "parse_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("parses.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("model_name", sa.String(length=255), nullable=False),
        sa.Column("vector", Vector(EMBEDDING_DIMENSIONS), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.UniqueConstraint(
            "parse_id", "model_name", name="uq_embeddings_parse_model"
        ),
    )
    op.create_index("ix_embeddings_parse", "embeddings", ["parse_id"])

    op.drop_index("ix_chunks_kind", table_name="chunks")
    op.drop_index("ix_chunks_parse", table_name="chunks")
    op.drop_table("chunks")
    op.drop_index("ix_profile_languages_iso", table_name="profile_languages")
    op.drop_table("profile_languages")
    op.drop_table("skill_review")
    op.drop_index("ix_profile_skills_skill", table_name="profile_skills")
    op.drop_table("profile_skills")
    op.drop_table("skills")
    op.drop_table("education_degree_map")
    op.drop_index("ix_profile_education_level", table_name="profile_education")
    op.drop_table("profile_education")
    op.drop_index("ix_profile_experiences_kind", table_name="profile_experiences")
    op.drop_table("profile_experiences")
    op.drop_index("ix_profiles_name_trgm", table_name="profiles")
    op.drop_index("ix_profiles_country_city", table_name="profiles")
    op.drop_index("ix_profiles_phone", table_name="profiles")
    op.drop_index("ix_profiles_email", table_name="profiles")
    op.drop_index("ix_profiles_document", table_name="profiles")
    op.drop_table("profiles")
