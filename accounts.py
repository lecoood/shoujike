from __future__ import annotations

import hashlib
import json
import re
import secrets
import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, ROUND_CEILING
from pathlib import Path

from argon2 import PasswordHasher
from argon2.exceptions import VerificationError
from fastapi import HTTPException


DAY = 86400
BEIJING = timezone(timedelta(hours=8))
PASSWORDS = PasswordHasher()


def now() -> int:
    return int(time.time())


def digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def money(value, maximum=1_000_000) -> int:
    try:
        amount = Decimal(str(value))
        if amount.is_finite() and 0 <= amount <= maximum:
            return int((amount * 1_000_000).to_integral_value(rounding=ROUND_CEILING))
    except (InvalidOperation, ValueError):
        pass
    raise HTTPException(400, "请输入有效的人民币金额。")


def email_address(value) -> str:
    email = str(value).strip().lower()
    if len(email) > 254 or not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email):
        raise HTTPException(400, "请输入有效邮箱。")
    return email


def password_hash(password: str) -> str:
    if not 12 <= len(password) <= 128:
        raise HTTPException(400, "请输入 12 至 128 个字符的密码。")
    return PASSWORDS.hash(password)


def status(account, timestamp: int) -> str:
    if account["disabled"]:
        return "disabled"
    if not account["password_hash"]:
        return "invited"
    expiry = account["expires_at"]
    if expiry is None or timestamp < expiry:
        return "active"
    return "retrieval" if timestamp < expiry + 7 * DAY else "expired"


class AccountStore:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def connection(self, write=False):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=15)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            if write:
                connection.execute("BEGIN IMMEDIATE")
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self, recover=True):
        with self.connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS accounts (
                    id TEXT PRIMARY KEY, email TEXT UNIQUE NOT NULL, role TEXT NOT NULL,
                    password_hash TEXT, disabled INTEGER NOT NULL DEFAULT 0,
                    duration_days INTEGER DEFAULT 7, expires_at INTEGER,
                    billing TEXT NOT NULL DEFAULT 'shared', daily_limit INTEGER NOT NULL DEFAULT 10,
                    budget INTEGER NOT NULL DEFAULT 10000000, allowed_models TEXT NOT NULL DEFAULT '[]',
                    shared_repair INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS links (
                    token TEXT PRIMARY KEY, account_id TEXT REFERENCES accounts(id),
                    kind TEXT NOT NULL, expires_at INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY, account_id TEXT REFERENCES accounts(id), expires_at INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS login_limits (
                    scope TEXT PRIMARY KEY, attempts INTEGER NOT NULL, until INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, account_id TEXT NOT NULL REFERENCES accounts(id),
                    day TEXT NOT NULL, billing TEXT NOT NULL, status TEXT NOT NULL, payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS stopped_jobs (job_id TEXT PRIMARY KEY REFERENCES jobs(id));
                CREATE INDEX IF NOT EXISTS jobs_account_day ON jobs(account_id, day);
                CREATE TABLE IF NOT EXISTS charges (
                    job_id TEXT REFERENCES jobs(id), round INTEGER, reserved INTEGER NOT NULL,
                    amount INTEGER NOT NULL DEFAULT 0, state TEXT NOT NULL,
                    PRIMARY KEY(job_id, round)
                );
            """)
        if not recover:
            return
        with self.connection(write=True) as db:
            db.execute("UPDATE charges SET state='unknown', amount=reserved WHERE state='in_flight'")
            db.execute("UPDATE charges SET state='released' WHERE state='reserved'")
            rows = db.execute("SELECT id,payload FROM jobs WHERE status IN ('queued','running')").fetchall()
            for row in rows:
                job = json.loads(row["payload"])
                job.update(status="failed", stage="failed", message="服务已重启，任务已停止。已发出的请求可能产生费用。")
                db.execute("UPDATE jobs SET status='failed',payload=? WHERE id=?", (json.dumps(job), row["id"]))

    def bootstrap(self, email, password):
        hashed = password_hash(password)
        with self.connection(write=True) as db:
            if db.execute("SELECT 1 FROM accounts WHERE role='admin'").fetchone():
                raise ValueError("管理员已存在，请使用后台管理账号。")
            db.execute(
                "INSERT INTO accounts(id,email,role,password_hash) VALUES('admin',?,'admin',?)",
                (email_address(email), hashed),
            )

    def _new_link(self, db, account_id, kind):
        token = secrets.token_urlsafe(32)
        db.execute("DELETE FROM links WHERE account_id=? AND kind=?", (account_id, kind))
        db.execute("INSERT INTO links VALUES(?,?,?,?)", (digest(token), account_id, kind, now() + 48 * 3600))
        return token

    def invite(self, email, duration, cutoff, billing, daily, budget, allowed, repair):
        account_id = uuid.uuid4().hex
        try:
            with self.connection(write=True) as db:
                db.execute(
                    """INSERT INTO accounts(id,email,role,duration_days,expires_at,billing,daily_limit,
                       budget,allowed_models,shared_repair) VALUES(?,?,'member',?,?,?,?,?,?,?)""",
                    (account_id, email, duration, cutoff, billing, daily, budget, json.dumps(allowed), repair),
                )
                return self._new_link(db, account_id, "activate")
        except sqlite3.IntegrityError as exc:
            raise HTTPException(409, "该邮箱已存在。") from exc

    def change_member(self, account_id, action, values):
        with self.connection(write=True) as db:
            account = db.execute("SELECT * FROM accounts WHERE id=? AND role='member'", (account_id,)).fetchone()
            if not account:
                raise HTTPException(404, "账号不存在。")
            if action in {"invite", "reset"}:
                if account["disabled"] or bool(account["password_hash"]) != (action == "reset"):
                    raise HTTPException(409, "当前账号状态无法生成此链接。")
                return self._new_link(db, account_id, "reset" if action == "reset" else "activate")
            if action == "disable":
                db.execute("UPDATE accounts SET disabled=1 WHERE id=?", (account_id,))
                db.execute("DELETE FROM sessions WHERE account_id=?", (account_id,))
                db.execute("DELETE FROM links WHERE account_id=?", (account_id,))
            elif action == "enable":
                db.execute("UPDATE accounts SET disabled=0 WHERE id=?", (account_id,))
            elif action == "renew":
                if not account["password_hash"]:
                    raise HTTPException(409, "请先激活账号。")
                baseline = max(now(), account["expires_at"] or 0)
                db.execute("UPDATE accounts SET expires_at=? WHERE id=?", (baseline + values * DAY, account_id))
            elif action == "settings":
                db.execute(
                    """UPDATE accounts SET billing=?, daily_limit=?, budget=?, allowed_models=?, shared_repair=?
                       WHERE id=?""",
                    (*values, account_id),
                )
            elif action == "deadline":
                duration, cutoff = values
                if account["password_hash"]:
                    if cutoff is None:
                        raise HTTPException(400, "已激活的账号请使用指定截止时间或续期。")
                    db.execute("UPDATE accounts SET expires_at=? WHERE id=?", (cutoff, account_id))
                else:
                    db.execute("UPDATE accounts SET duration_days=?,expires_at=? WHERE id=?", (duration, cutoff, account_id))

    def redeem(self, token, password, kind):
        token_hash = digest(token)
        with self.connection() as db:
            link = db.execute("SELECT expires_at FROM links WHERE token=? AND kind=?", (token_hash, kind)).fetchone()
            if not link or link["expires_at"] <= now():
                raise HTTPException(400, "链接已失效，请联系管理员。")
        hashed = password_hash(password)
        with self.connection(write=True) as db:
            link = db.execute("SELECT * FROM links WHERE token=? AND kind=?", (token_hash, kind)).fetchone()
            if not link or link["expires_at"] <= now():
                raise HTTPException(400, "链接已失效，请联系管理员。")
            account_id = link["account_id"]
            account = self._account(db, account_id)
            if account["disabled"] or bool(account["password_hash"]) != (kind == "reset"):
                raise HTTPException(400, "链接已失效，请联系管理员。")
            expiry = account["expires_at"]
            if kind == "activate":
                if account["duration_days"] is not None:
                    expiry = now() + account["duration_days"] * DAY
                if expiry <= now():
                    raise HTTPException(400, "指定截止时间已过，请联系管理员。")
            db.execute("UPDATE accounts SET password_hash=?,expires_at=? WHERE id=?", (hashed, expiry, account_id))
            db.execute("DELETE FROM links WHERE account_id=?", (account_id,))
            db.execute("DELETE FROM sessions WHERE account_id=?", (account_id,))

    def login(self, email, password, client):
        timestamp = now()
        scopes = [f"client:{client}", f"email:{email}"]
        with self.connection(write=True) as db:
            db.execute("DELETE FROM login_limits WHERE until<=?", (timestamp,))
            db.execute("DELETE FROM sessions WHERE expires_at<=?", (timestamp,))
            for scope in scopes:
                record = db.execute("SELECT attempts FROM login_limits WHERE scope=?", (scope,)).fetchone()
                if record and record["attempts"] >= (30 if scope.startswith("client:") else 10):
                    raise HTTPException(429, "尝试过多，请稍后再试。")
                db.execute("""INSERT INTO login_limits VALUES(?,1,?)
                              ON CONFLICT(scope) DO UPDATE SET attempts=attempts+1""", (scope, timestamp + 600))
            account = db.execute("SELECT * FROM accounts WHERE email=?", (email,)).fetchone()
        try:
            valid = account and account["password_hash"] and PASSWORDS.verify(account["password_hash"], password)
        except VerificationError:
            valid = False
        if not valid:
            raise HTTPException(401, "邮箱或密码错误。")
        with self.connection(write=True) as db:
            current = self._account(db, account["id"])
            if current["password_hash"] != account["password_hash"] or status(current, now()) not in {"active", "retrieval"}:
                raise HTTPException(403, "账号当前无法登录，请联系管理员。")
            token = secrets.token_urlsafe(32)
            db.execute("INSERT INTO sessions VALUES(?,?,?)", (digest(token), account["id"], now() + 7 * DAY))
            db.execute("DELETE FROM login_limits WHERE scope=?", (scopes[1],))
        return token

    def _account(self, db, account_id):
        account = db.execute("SELECT * FROM accounts WHERE id=?", (account_id,)).fetchone()
        if not account:
            raise HTTPException(404, "账号不存在。")
        return account

    def session(self, token):
        if not token or len(token) > 128:
            return None
        with self.connection() as db:
            row = db.execute(
                """SELECT a.* FROM sessions s JOIN accounts a ON a.id=s.account_id
                   WHERE s.token=? AND s.expires_at>?""", (digest(token), now()),
            ).fetchone()
            return dict(row) if row else None

    def logout(self, token):
        with self.connection(write=True) as db:
            db.execute("DELETE FROM sessions WHERE token=?", (digest(token),))

    def revoke_login_links(self):
        with self.connection(write=True) as db:
            db.execute("DELETE FROM sessions")
            db.execute("DELETE FROM links")

    def _usage(self, db, account_id, timestamp=None):
        day = datetime.fromtimestamp(now() if timestamp is None else timestamp, BEIJING).date().isoformat()
        daily = db.execute("SELECT count(*) FROM jobs WHERE account_id=? AND day=?", (account_id, day)).fetchone()[0]
        totals = db.execute(
            """SELECT
                 coalesce(sum(CASE WHEN c.state IN ('reserved','in_flight') THEN c.reserved ELSE 0 END),0),
                 coalesce(sum(c.amount),0)
               FROM charges c JOIN jobs j ON c.job_id=j.id WHERE j.account_id=? AND j.billing='shared'""",
            (account_id,),
        ).fetchone()
        return daily, totals[0], totals[1]

    def public(self, account, detail=False):
        current_status = status(account, now())
        account = dict(account)
        account.pop("password_hash")
        with self.connection() as db:
            daily, reserved, spent = self._usage(db, account["id"])
            if detail:
                account["charges"] = [dict(row) for row in db.execute(
                    """SELECT c.job_id,c.round,c.amount,c.reserved,c.state,j.billing FROM charges c
                       JOIN jobs j ON c.job_id=j.id WHERE j.account_id=? ORDER BY c.rowid DESC LIMIT 100""",
                    (account["id"],),
                )]
        account.update(status=current_status, daily_used=daily,
                       reserved_rmb=reserved / 1_000_000, spent_rmb=spent / 1_000_000,
                       budget_rmb=account.pop("budget") / 1_000_000,
                       allowed_models=json.loads(account["allowed_models"]))
        return account

    def members(self):
        with self.connection() as db:
            rows = db.execute("SELECT * FROM accounts WHERE role='member' ORDER BY email").fetchall()
        return [self.public(row) for row in rows]

    def member_usage(self, account_id):
        with self.connection() as db:
            account = self._account(db, account_id)
        return self.public(account, detail=True)

    def submit(self, account_id, job, reserve, billing):
        with self.connection(write=True) as db:
            timestamp = now()
            day = datetime.fromtimestamp(timestamp, BEIJING).date().isoformat()
            account = self._account(db, account_id)
            self._active(account, billing)
            daily, held, spent = self._usage(db, account_id, timestamp)
            if account["role"] != "admin" and daily >= account["daily_limit"]:
                raise HTTPException(429, "今日任务额度已用完。")
            if billing == "shared" and held + spent + reserve > account["budget"]:
                raise HTTPException(429, "账号共享模型剩余预算不足。")
            db.execute("INSERT INTO jobs VALUES(?,?,?,?,?,?)",
                       (job["job_id"], account_id, day, billing, "queued", json.dumps(job)))
            self._reserve(db, job["job_id"], 1, reserve)

    def _active(self, account, billing):
        if status(account, now()) != "active":
            raise HTTPException(403, "账号已到期或停用，任务已停止。")
        if account["role"] != "admin" and account["billing"] != billing:
            raise HTTPException(403, "账号的模型付费方式已变更，请重新提交任务。")

    def _reserve(self, db, job_id, round_number, amount):
        db.execute("INSERT INTO charges VALUES(?,?,?,0,'reserved')", (job_id, round_number, amount))

    def start_charge(self, job_id, round_number, reserve, profile_id, repair):
        with self.connection(write=True) as db:
            job = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            account = self._account(db, job["account_id"])
            self._active(account, job["billing"])
            if db.execute("SELECT 1 FROM stopped_jobs WHERE job_id=?", (job_id,)).fetchone():
                raise HTTPException(403, "任务已停止，已发出的请求按实际账单结算。")
            if job["billing"] == "shared":
                allowed = account["shared_repair"] if repair else profile_id in json.loads(account["allowed_models"])
                if not allowed:
                    raise HTTPException(403, "该账号的模型使用权限已撤回。")
                _, held, spent = self._usage(db, account["id"])
                if held + spent + (reserve if round_number > 1 else 0) > account["budget"]:
                    raise HTTPException(429, "账号共享模型剩余预算不足。")
            if round_number > 1:
                self._reserve(db, job_id, round_number, reserve)
            updated = db.execute(
                "UPDATE charges SET state='in_flight' WHERE job_id=? AND round=? AND state='reserved'",
                (job_id, round_number),
            )
            if updated.rowcount != 1:
                raise HTTPException(409, "任务费用预留已关闭。")

    def check_job(self, account_id, billing):
        with self.connection() as db:
            self._active(self._account(db, account_id), billing)

    def restore_rejected_charge(self, job_id, round_number):
        with self.connection(write=True) as db:
            updated = db.execute(
                "UPDATE charges SET state='reserved' WHERE job_id=? AND round=? AND state='in_flight'",
                (job_id, round_number),
            )
            if updated.rowcount != 1:
                raise HTTPException(409, "任务费用预留已关闭。")

    def settle(self, job_id, round_number, actual, estimate, failed=False):
        amount = money(actual) if actual is not None else (estimate or 0)
        state = "actual" if actual is not None else ("unknown" if failed or estimate is None else "estimated")
        with self.connection(write=True) as db:
            if state == "unknown":
                db.execute(
                    "UPDATE charges SET state=?,amount=reserved WHERE job_id=? AND round=? AND state='in_flight'",
                    (state, job_id, round_number),
                )
            else:
                db.execute(
                    "UPDATE charges SET state=?,amount=? WHERE job_id=? AND round=? AND state='in_flight'",
                    (state, amount, job_id, round_number),
                )

    def save_job(self, job):
        job_id = job["job_id"]
        with self.connection(write=True) as db:
            db.execute("UPDATE jobs SET status=?,payload=? WHERE id=?", (job["status"], json.dumps(job), job_id))
            if job["status"] in {"failed", "succeeded", "cancelled"}:
                db.execute("UPDATE charges SET state='released' WHERE job_id=? AND state='reserved'", (job_id,))

    def jobs(self, account_id):
        with self.connection() as db:
            return [json.loads(row[0]) for row in db.execute(
                """SELECT payload FROM jobs WHERE account_id=?
                   ORDER BY status IN ('queued','running') DESC, rowid DESC
                   LIMIT 100 + (SELECT COUNT(*) FROM jobs WHERE account_id=? AND status IN ('queued','running'))""",
                (account_id, account_id),
            )]

    def job(self, account_id, job_id):
        with self.connection() as db:
            row = db.execute("SELECT payload FROM jobs WHERE account_id=? AND id=?", (account_id, job_id)).fetchone()
            if not row:
                raise HTTPException(404, "任务不存在。")
            return json.loads(row[0])

    def cancel_waiting(self, account_id):
        with self.connection(write=True) as db:
            db.execute(
                """INSERT OR IGNORE INTO stopped_jobs
                   SELECT id FROM jobs WHERE account_id=? AND status='running'""", (account_id,),
            )
            rows = db.execute("SELECT id,payload FROM jobs WHERE account_id=? AND status='queued'", (account_id,)).fetchall()
            for row in rows:
                job = json.loads(row["payload"])
                job.update(status="cancelled", stage="cancelled", message="账号到期、停用或付费方式变更，排队任务已取消。")
                db.execute("UPDATE jobs SET status='cancelled',payload=? WHERE id=?", (json.dumps(job), row["id"]))
                db.execute("UPDATE charges SET state='released' WHERE job_id=? AND state='reserved'", (row["id"],))

    def cancel_inactive(self):
        with self.connection() as db:
            inactive = db.execute(
                """SELECT DISTINCT a.id FROM accounts a JOIN jobs j ON j.account_id=a.id
                   WHERE j.status IN ('queued','running') AND (a.disabled=1 OR a.expires_at<=?)""", (now(),),
            ).fetchall()
        for account in inactive:
            self.cancel_waiting(account["id"])
