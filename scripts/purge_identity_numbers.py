"""Delete Aadhaar and PAN numbers that were stored before the app stopped collecting them.

The API also does this at every startup, so running this script is optional. Dry run by default:

    python scripts/purge_identity_numbers.py            # report how many accounts hold them
    python scripts/purge_identity_numbers.py --apply    # remove the stored values
"""
import sys

from app.services.users import purge_retired_identity_fields


def main():
    apply = "--apply" in sys.argv
    found = purge_retired_identity_fields(apply=apply)
    if apply:
        print(f"Removed identity numbers from {found} account(s).")
    else:
        print(f"{found} account(s) hold identity numbers. Re-run with --apply to remove them.")


if __name__ == "__main__":
    main()
