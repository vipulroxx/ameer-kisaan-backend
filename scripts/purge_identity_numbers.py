"""Delete Aadhaar and PAN numbers that were stored before the app stopped collecting them.

Dry run by default; nothing is changed until --apply is passed:

    python scripts/purge_identity_numbers.py            # report how many accounts hold them
    python scripts/purge_identity_numbers.py --apply    # remove the stored values
"""
import sys

from app.db.dynamo import table

FIELDS = ["aadhar_enc", "aadhar_masked", "pan_enc", "pan_masked"]


def main():
    apply = "--apply" in sys.argv
    users = table("users")
    found = removed = 0
    kwargs = {}
    while True:
        page = users.scan(**kwargs)
        for item in page.get("Items", []):
            present = [f for f in FIELDS if f in item]
            if not present:
                continue
            found += 1
            if apply:
                users.update_item(
                    Key={"pk": item["pk"]},
                    UpdateExpression="REMOVE " + ", ".join(present),
                )
                removed += 1
        if "LastEvaluatedKey" not in page:
            break
        kwargs["ExclusiveStartKey"] = page["LastEvaluatedKey"]
    if apply:
        print(f"Removed identity numbers from {removed} account(s).")
    else:
        print(f"{found} account(s) hold identity numbers. Re-run with --apply to remove them.")


if __name__ == "__main__":
    main()
