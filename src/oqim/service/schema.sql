CREATE TABLE IF NOT EXISTS financings (
    id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    fingerprint  text   NOT NULL UNIQUE,          -- one contract, one financing: enforced here
    request_id   text   NOT NULL UNIQUE,          -- one client request, one effect
    lot_number   text   NOT NULL,
    amount       bigint NOT NULL CHECK (amount > 0),
    advance      bigint NOT NULL CHECK (advance > 0 AND advance <= amount),
    fee          bigint NOT NULL CHECK (fee >= 0),
    probability  double precision NOT NULL,
    grade        char(1) NOT NULL,
    paid         bigint CHECK (paid >= 0),        -- NULL until the customer pays
    loss         bigint CHECK (loss >= 0),
    created_at   timestamptz NOT NULL DEFAULT now(),
    CHECK ((paid IS NULL) = (loss IS NULL))
);
