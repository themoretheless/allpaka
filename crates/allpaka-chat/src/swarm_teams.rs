//! A team is a reusable roster, not a saved conversation. Only identifiers
//! cross this boundary. Credentials are resolved by the selected Studio.
use crate::{
    bad_request, blocking, conflict, internal, not_found, state_file, swarm, types::SwarmConfig,
    ApiError, ApiResult, App,
};
use anyhow::{bail, Result};
use axum::{extract::State, Json};
use serde::{Deserialize, Serialize};
use std::path::Path;

const STORE: &str = "swarm-teams";
const LABEL: &str = "swarm teams";

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Team {
    #[serde(default)]
    id: String,
    #[serde(default)]
    revision: u32,
    name: String,
    swarm: SwarmConfig,
}

impl Team {
    fn validate(&self) -> Result<()> {
        if !crate::storage::valid_id(&self.id) || self.revision == 0 {
            bail!("Invalid team identity");
        }
        if self.name.trim().is_empty()
            || self.name.chars().count() > 80
            || self.name.chars().any(char::is_control)
        {
            bail!("Укажите название команды до 80 символов");
        }
        swarm::validate_roster(&self.swarm)?;
        for m in &self.swarm.members {
            if m.worker.len() > 1024 || m.worker.ends_with(".joined.allpaka.invalid") {
                bail!("Сохраните имя компьютера вместо временного подключения");
            }
            if m.worker.is_empty()
                && !m.worker_name.is_empty()
                && (!m.model_only || m.provider != "local")
            {
                bail!("Подключение по имени поддерживает только локальные модели без файлов");
            }
        }
        if self.swarm.synthesis_provider.len() > 200 || self.swarm.synthesis_model.len() > 200 {
            bail!("Проверьте модель итогового ответа");
        }
        Ok(())
    }

    fn commit(mut self, path: &Path) -> Result<Self, ApiError> {
        self.name = self.name.trim().to_owned();
        let creating = self.id.is_empty() && self.revision == 0;
        if creating {
            self.id = crate::evaluation::new_id();
        }
        for member in &mut self.swarm.members {
            // Temporary routes are scoped to one confirmed TLS connection.
            // A future selection must bind to a current, approved connection.
            if !member.worker.is_empty() {
                let url =
                    crate::remote_worker::validate_url(&member.worker).map_err(bad_request)?;
                if url
                    .host_str()
                    .is_some_and(|h| h.ends_with(".joined.allpaka.invalid"))
                {
                    if member.worker_name.is_empty() {
                        return Err(bad_request("Укажите имя подключённого компьютера"));
                    }
                    member.worker.clear();
                    member.worker_project.clear();
                    member.model_only = true;
                } else {
                    member.worker = url.origin().ascii_serialization();
                }
            }
        }
        let expected = self.revision;
        self.revision = expected
            .checked_add(1)
            .ok_or_else(|| conflict("Team revision overflow"))?;
        self.validate().map_err(bad_request)?;
        state_file::modify_list(path, STORE, LABEL, Self::validate, |teams| {
            if teams.iter().any(|t| t.id != self.id && t.name.to_lowercase() == self.name.to_lowercase()) {
                return Err(conflict("Команда с таким названием уже есть"));
            }
            if creating {
                teams.push(self.clone());
            } else {
                let current = teams.iter_mut().find(|t|t.id == self.id)
                    .ok_or_else(|| not_found("Команда уже удалена"))?;
                if current.revision != expected {
                    return Err(conflict("Команда изменена в другом окне. Откройте её заново."));
                }
                *current = self.clone();
            }
            // Never commit a list the bounded state reader could not reload.
            if serde_json::to_vec(teams).map_err(internal)?.len() > state_file::MAX_STATE_BYTES {
                return Err(bad_request("Недостаточно места в каталоге команд. Сократите описания ролей или удалите ненужную команду."));
            }
            Ok(self)
        }).map_err(internal)?
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Removal {
    id: String,
    revision: u32,
}

impl Removal {
    fn commit(self, path: &Path) -> Result<bool, ApiError> {
        state_file::modify_list(path, STORE, LABEL, Team::validate, |teams| {
            let i = teams
                .iter()
                .position(|t| t.id == self.id)
                .ok_or_else(|| not_found("Команда уже удалена"))?;
            if teams[i].revision != self.revision {
                return Err(conflict(
                    "Команда изменена в другом окне. Откройте её заново.",
                ));
            }
            teams.remove(i);
            Ok(true)
        })
        .map_err(internal)?
    }
}

pub(crate) async fn list(State(app): State<App>) -> ApiResult<Vec<Team>> {
    blocking(move || {
        state_file::load_list(&app.data, STORE, LABEL, Team::validate)
            .map(Json)
            .map_err(internal)
    })
    .await
}
pub(crate) async fn save(State(app): State<App>, Json(team): Json<Team>) -> ApiResult<Team> {
    blocking(move || team.commit(&app.data).map(Json)).await
}
pub(crate) async fn remove(
    State(app): State<App>,
    Json(removal): Json<Removal>,
) -> ApiResult<bool> {
    blocking(move || removal.commit(&app.data).map(Json)).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn team() -> Team {
        serde_json::from_value(json!({"name":"Mac + Windows","swarm":{
            "members":[{"label":"First","provider":"local","model":"llama","model_only":true},
              {"label":"Other","provider":"local","model":"qwen","worker_name":"TMTL-PC",
              "worker":"https://abcd.joined.allpaka.invalid","model_only":true}],
            "synthesis_member":"First","dialogue_rounds":1}}))
        .unwrap()
    }
    #[test]
    fn survives_restart_without_temporary_routes_and_fails_closed_offline() {
        let root = std::env::temp_dir().join(crate::evaluation::new_id());
        let original = team().commit(&root).unwrap();
        assert!(team().commit(&root).is_err());
        let mut loaded = state_file::load_list(&root, STORE, LABEL, Team::validate)
            .unwrap()
            .remove(0);
        assert_eq!(loaded.swarm.members[1].worker_name, "TMTL-PC");
        assert!(loaded.swarm.members[1].worker.is_empty());
        assert!(swarm::validate(&loaded.swarm)
            .unwrap_err()
            .to_string()
            .contains("TMTL-PC"));
        assert_eq!(loaded.swarm.request_count(), 9);
        loaded.name = "Two machines".into();
        let saved = loaded.commit(&root).unwrap();
        assert!(original.clone().commit(&root).is_err());
        assert!(Removal {
            id: original.id,
            revision: 1
        }
        .commit(&root)
        .is_err());
        assert!(Removal {
            id: saved.id,
            revision: 2
        }
        .commit(&root)
        .unwrap());
        assert!(state_file::load_list(&root, STORE, LABEL, Team::validate)
            .unwrap()
            .is_empty());
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn bad_updates_never_corrupt_the_catalog() {
        let root = std::env::temp_dir().join(crate::evaluation::new_id());
        let good = team().commit(&root).unwrap();
        for worker in [
            "allpaka://example.org:1356/secret",
            "https://a:b@example.org",
            "https://example.org/?token=123",
        ] {
            let mut bad = good.clone();
            bad.swarm.members[1].worker = worker.to_string();
            assert!(bad.commit(&root).is_err());
        }
        let mut huge = good.clone();
        huge.swarm.members.clear();
        huge.swarm.synthesis_member.clear();
        for i in 0..6 {
            let mut member = good.swarm.members[0].clone();
            member.label = i.to_string();
            member.role = "🌿".repeat(4000);
            huge.swarm.members.push(member);
        }
        assert!(huge.commit(&root).is_err());
        assert_eq!(
            state_file::load_list(&root, STORE, LABEL, Team::validate).unwrap()[0].revision,
            1
        );
        std::fs::remove_dir_all(root).unwrap();
    }
}
