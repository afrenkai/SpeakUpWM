from argparse import ArgumentParser
from getpass import GetPassWarning, getpass
from json import dumps
from re import fullmatch
from secrets import token_hex, token_urlsafe
from sys import stdin
from warnings import catch_warnings, simplefilter
import modal
from argon2 import PasswordHasher
from Demo.backend.schema import normalize_username


def read_accounts(count: int) -> dict[str, str]:
    """
    Prompt for credentials and hash the passwords.

    @param: count - Number of accounts to create. (int)

    Returns:
        dict[str, str] - Normalized usernames mapped to password hashes.

    Raises:
        SystemExit: If hidden input is unavailable or a credential fails validation.
    """
    if not stdin.isatty():
        raise SystemExit("Use an interactive terminal with hidden input.")
    hasher = PasswordHasher()
    accounts: dict[str, str] = {}
    with catch_warnings():
        simplefilter("error", GetPassWarning)
        try:
            for number in range(1, count + 1):
                username = normalize_username(getpass(f"Username for account {number}: "))
                if username is None or username in accounts:
                    raise SystemExit("Use a unique username with 3–64 letters, digits, dots, underscores, or hyphens.")
                password = getpass("Password: ")
                if not 15 <= len(password) <= 256:
                    raise SystemExit("Use a password with 15–256 characters.")
                if password != getpass("Confirm password: "):
                    raise SystemExit("The passwords differ.")
                accounts[username] = hasher.hash(password)
                del password
        except (GetPassWarning, EOFError):
            raise SystemExit("The terminal could not collect hidden input.") from None
    return accounts


def main() -> None:
    """
    Create the secret or replace all accounts and rotate the session key.

    Raises:
        SystemExit: If Modal cannot save the authentication secret.
    """
    parser = ArgumentParser(description="Provision password accounts in a Modal Secret.")
    parser.add_argument("--accounts", type=int, default=1, help="Number of accounts to provision.")
    parser.add_argument(
        "--replace-xid",
        help="Replace the complete account list at this existing secret reference.",
    )
    options = parser.parse_args()
    if options.accounts < 1:
        parser.error("Provision at least one account.")
    if options.replace_xid is not None and not fullmatch(r"speakup-auth-[a-f0-9]{32}", options.replace_xid):
        parser.error("Supply the authentication XID returned by provisioning.")
    accounts = read_accounts(options.accounts)
    values = {
        "SPEAKUP_PASSWORD_HASHES": dumps(accounts),
        "SPEAKUP_SESSION_SECRET": token_urlsafe(48),
    }
    xid = options.replace_xid or f"speakup-auth-{token_hex(16)}"
    try:
        if options.replace_xid:
            modal.Secret.from_name(xid, environment_name="main").update(values)
        else:
            modal.Secret.objects.create(xid, values, environment_name="main")
    except modal.exception.Error:
        raise SystemExit("Modal could not save the authentication secret.") from None
    print(f"SPEAKUP_AUTH_XID={xid}")


if __name__ == "__main__":
    main()
