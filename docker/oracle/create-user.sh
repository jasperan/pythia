#!/bin/bash
# Runs inside the Oracle container on every start (mounted into /opt/oracle/scripts/startup).
# Creates the least-privileged account Pythia connects as, and keeps its password in step with
# PYTHIA_ORACLE_PASSWORD. Tables are created by Pythia itself.
#
# The image sources this file, so it must not `exit` or change shell options.

if [ -z "${PYTHIA_ORACLE_PASSWORD:-}" ]; then
  echo "pythia: PYTHIA_ORACLE_PASSWORD is not set, skipping user creation"
else
  sqlplus -s / as sysdba <<SQL
whenever sqlerror exit failure
set feedback off
alter session set container = FREEPDB1;
declare
  procedure run(stmt varchar2, ignore_code number) is
  begin
    execute immediate stmt;
  exception when others then
    if sqlcode != ignore_code then raise; end if;
  end;
begin
  -- The -lite image ships without a USERS tablespace, and VECTOR columns need one with automatic
  -- segment space management, which SYSTEM is not.
  run(q'[create tablespace pythia_data datafile '/opt/oracle/oradata/FREE/FREEPDB1/pythia01.dbf'
         size 64m autoextend on next 64m]', -1543);
  run(q'[create user pythia identified by "${PYTHIA_ORACLE_PASSWORD}"
         default tablespace pythia_data quota unlimited on pythia_data]', -1920);
  execute immediate q'[alter user pythia identified by "${PYTHIA_ORACLE_PASSWORD}" account unlock]';
  execute immediate 'grant db_developer_role to pythia';
end;
/
SQL
  echo "pythia: database user ready"
fi
