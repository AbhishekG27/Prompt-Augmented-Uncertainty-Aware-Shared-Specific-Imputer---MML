# Cleaning Git History to Remove API Key

GitHub detected an OpenAI API key in your commit history. Follow these steps to clean it up:

## Option 1: Remove from History (Recommended)

This will rewrite git history to remove the API key completely:

```powershell
# Install git-filter-repo (if not installed)
# pip install git-filter-repo

# Remove the API key from all commits
git filter-repo --path __pycache__/demo_pauis.cpython-311.pyc --invert-paths

# Or use BFG Repo-Cleaner (alternative)
# java -jar bfg.jar --delete-files demo_pauis.cpython-311.pyc
```

## Option 2: Use GitHub's Secret Scanning Unblock (Quick Fix)

If you don't want to rewrite history:

1. Go to the URL provided in the error:
   ```
   https://github.com/AbhishekG27/Prompt-Augmented-Uncertainty-Aware-Shared-Specific-Imputer---MML/security/secret-scanning/unblock-secret/36TEAS9HWA7Rewe71myIJFp2H24
   ```

2. Click "Allow secret" (only if the key is no longer valid/rotated)

3. Then push again:
   ```powershell
   git push origin main
   ```

## Option 3: Commit Current Changes and Push

Since we've already removed the API key from source code and added `.gitignore`:

```powershell
# Stage all changes
git add .

# Commit the removal of __pycache__ files
git commit -m "Remove __pycache__ files and add .gitignore to prevent API key exposure"

# Force push (WARNING: This rewrites history)
# Only do this if you're the only one working on this repo
git push origin main --force
```

## Recommended: Complete Cleanup

1. **Commit current changes:**
   ```powershell
   git add .
   git commit -m "Remove __pycache__ files and secure API key handling"
   ```

2. **Use git filter-repo to remove from history:**
   ```powershell
   pip install git-filter-repo
   git filter-repo --path __pycache__/demo_pauis.cpython-311.pyc --invert-paths --force
   ```

3. **Force push (if working alone):**
   ```powershell
   git push origin main --force
   ```

## Verify No Secrets Remain

```powershell
# Search for any remaining API keys
git log --all --full-history --source -S "sk-proj" -- "*.py" "*.pyc"
```

If nothing is found, you're good to go!

