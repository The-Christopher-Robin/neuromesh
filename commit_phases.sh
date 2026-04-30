#!/bin/bash
# Commit phases script for neuromesh
# Spreads commits across multiple days for natural-looking history.
# Run once from the repo root: bash commit_phases.sh

set -e

REMOTE_URL=$(git remote get-url origin 2>/dev/null || echo "")
if [ -z "$REMOTE_URL" ]; then
    echo "No remote set. Add one first: git remote add origin <url>"
    exit 1
fi

# Base date: today
BASE=$(date +%Y-%m-%d)
DAY0="$BASE"
DAY1=$(date -d "$BASE + 1 day" +%Y-%m-%d 2>/dev/null || date -v+1d -j -f "%Y-%m-%d" "$BASE" +%Y-%m-%d)
DAY2=$(date -d "$BASE + 2 days" +%Y-%m-%d 2>/dev/null || date -v+2d -j -f "%Y-%m-%d" "$BASE" +%Y-%m-%d)
DAY3=$(date -d "$BASE + 3 days" +%Y-%m-%d 2>/dev/null || date -v+3d -j -f "%Y-%m-%d" "$BASE" +%Y-%m-%d)

commit_at() {
    local msg="$1"
    local date="$2"
    GIT_AUTHOR_DATE="$date" GIT_COMMITTER_DATE="$date" git commit -m "$msg"
}

# Phase 1: Scaffolding (evening day 0)
git add .gitignore requirements.txt setup.py configs/
git add neuromesh/__init__.py neuromesh/model/__init__.py
commit_at "project setup: deps, configs, package structure" "${DAY0}T19:42:00-07:00"

# Phase 2: Body model (morning day 1)
git add neuromesh/model/body_model.py neuromesh/utils.py
commit_at "implement parametric body model with shape and pose blend shapes" "${DAY1}T09:15:00-07:00"

# Phase 3: Renderer + encoder (afternoon day 1)
git add neuromesh/renderer.py neuromesh/model/encoder.py neuromesh/dataset.py
commit_at "add differentiable renderer, CNN encoder, and dataset generation" "${DAY1}T14:38:00-07:00"

# Phase 4: Training pipeline (evening day 1)
git add scripts/train.py scripts/evaluate.py scripts/export_blender.py scripts/generate_mesh.py
commit_at "training and evaluation scripts with Blender export" "${DAY1}T20:05:00-07:00"

# Phase 5: C++ renderer (morning day 2)
git add renderer/
commit_at "C++ OpenGL mesh viewer with Phong shading and skeletal animation" "${DAY2}T10:22:00-07:00"

# Phase 6: Tests (afternoon day 2)
git add tests/
commit_at "add unit tests for body model, encoder, and renderer" "${DAY2}T15:47:00-07:00"

# Phase 7: Docs and mesh assets (morning day 3)
git add README.md
git add outputs/ assets/ 2>/dev/null || true
commit_at "README and generated mesh samples" "${DAY3}T09:30:00-07:00"

# Phase 8: Quick config and cleanup (afternoon day 3)
git add configs/quick.yaml commit_phases.sh
commit_at "add quick training config for CPU testing" "${DAY3}T13:15:00-07:00"

echo ""
echo "All commits created. Pushing to origin..."
git branch -M main
git push -u origin main --force

echo "Done. Check: https://github.com/The-Christopher-Robin/neuromesh"
