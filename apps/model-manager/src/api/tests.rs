use super::*;
use crate::{catalog, library::Library, storage::Store, transfer::Hub};
use tempfile::tempdir;

fn offline(root: &std::path::Path) -> Api {
    Api::testing(Client::private(
        Library::new(
            Store::open(root).unwrap(),
            Hub::new().unwrap(),
            catalog::bundled().unwrap(),
            vec![],
            None,
        )
        .unwrap(),
    ))
}

#[test]
fn standalone_cli_does_not_abandon_background_jobs() {
    let tmp = tempdir().unwrap();
    let mut api = offline(tmp.path());
    api.one_shot = true;
    let id = api.call("models_list", &json!({})).unwrap()["models"][0]["id"].clone();
    for name in ["models_download", "models_resume", "models_probe"] {
        let err = api.call(name, &json!({"id":id,"wait":false})).unwrap_err();
        assert!(err.to_string().contains("wait=false"));
    }
    assert_eq!(
        api.call("models_list", &json!({"scope":"queue"})).unwrap()["total"],
        0
    );
}

#[test]
fn stdio_negotiates_lists_direct_calls_and_handles_bad_frames() {
    let tmp = tempdir().unwrap();
    let mut api = offline(tmp.path());
    let requests=[
        "not json".into(),
        json!({"jsonrpc":"2.0","method":"initialize","id":1,"params":{"protocolVersion":"2024-11-05"}}).to_string(),
        json!({"jsonrpc":"2.0","method":"notifications/initialized"}).to_string(),
        json!({"jsonrpc":"2.0","method":"tools/list","id":2}).to_string(),
        json!({"jsonrpc":"2.0","method":"tools/call","id":"local","params":{"name":"models_list","arguments":{"query":"gemma 270M"}}}).to_string(),
        json!({"jsonrpc":"2.0","method":"tools/call","id":4,"params":{"name":"models_cancel","arguments":{"id":"anything"}}}).to_string(),
        json!({"jsonrpc":"2.0","method":"tools/call","id":5,"params":{"name":"arbitrary_shell"}}).to_string(),
        json!({"jsonrpc":"2.0","method":"ping","id":6}).to_string(),
    ];
    for mode in [false, true] {
        let mut data = Vec::new();
        api.stdio(mode, requests.join("\n").as_bytes(), &mut data)
            .unwrap();
        let responses: Vec<Value> = std::str::from_utf8(&data)
            .unwrap()
            .lines()
            .map(|s| serde_json::from_str(s).unwrap())
            .collect();
        assert_eq!(responses.len(), requests.len() - 1);
        assert_eq!(responses[0]["error"]["code"], -32700);
        assert_eq!(responses[1]["result"]["protocolVersion"], "2024-11-05");
        let listed = responses[2]["result"]["tools"].as_array().unwrap();
        assert_eq!(listed.len(), if mode { 2 } else { tools().len() });
        if mode {
            assert_eq!(listed[0]["name"], "search");
            assert_eq!(listed[1]["name"], "execute");
        }
        assert_eq!(responses[3]["id"], "local");
        let result = &responses[3]["result"];
        assert_eq!(result["structuredContent"]["total"], 1);
        assert_eq!(
            serde_json::from_str::<Value>(result["content"][0]["text"].as_str().unwrap()).unwrap(),
            result["structuredContent"]
        );
        assert_eq!(responses[4]["result"]["isError"], true);
        assert_eq!(responses[5]["error"]["code"], -32602);
        assert_eq!(responses[6]["result"], json!({}));
    }
}
#[test]
fn plans_bind_values_select_models_and_reject_invalid_commands() {
    let tmp = tempdir().unwrap();
    let mut api = offline(tmp.path());
    let data=api.call("execute",&json!({"steps":[
        {"tool":"models_list","args":{"provider":"hf","query":"gemma"},"as":"items"},
        {"op":"len","input":"$items.models","as":"count"},
        {"op":"filter","input":"$items.models","field":"quant","equals":"Q6_K","as":"q"},
        {"op":"first","input":"$q","as":"first"},
        {"tool":"models_status","args":{"id":"$first.id"},"as":"selected"},
        {"op":"get","input":"$selected","field":"files.0.source","as":"file"}
    ],"return":{"count":"$count","name":"$selected.name","filename":"$file","live":"$selected.running"}})).unwrap();
    assert_eq!(data["result"]["name"], "Gemma 3 270M IT");
    assert!(data["result"]["filename"]
        .as_str()
        .unwrap()
        .ends_with("Q6_K.gguf"));
    assert_eq!(data["result"]["count"], 3);
    assert!(data["result"]["live"].is_null());
    for step in [
        json!({"tool":"execute","args":{"steps":[]}}),
        json!({"op":"get","input":"$missing"}),
        json!({"tool":"models_probe","args":{"path":"../external"}}),
        json!({"tool":"models_cancel","args":{"id":"example","confirm":false}}),
        json!({"tool":"models_lookup","args":{"provider":"https","repository":"https://example.org/other.json"}}),
        json!({"tool":"models_list","args":{"limit":257}}),
        json!({"tool":"models_list","args":{"query":"$x"}}),
        json!({"tool":"function_not_allowed"}),
        json!({"op":"eval","input":"shell"}),
    ] {
        assert!(
            api.call("execute", &json!({"steps":[step]})).is_err(),
            "{step}"
        );
    }
    assert!(api
        .call(
            "execute",
            &json!({"steps":vec![json!({"tool":"models_list"});33]})
        )
        .is_err());
    assert!(api
        .call("models_probe", &json!({"id":"not-an-id"}))
        .is_err());
}

#[test]
fn local_discovery_rechecks_changes_and_never_deletes_user_files() {
    let tmp = tempdir().unwrap();
    let path = tmp.path().join("some user's model.gguf");
    std::fs::write(&path, crate::tests::PAYLOAD).unwrap();
    let mut api = offline(tmp.path());
    let rows = api
        .call("models_list", &json!({"scope":"downloaded"}))
        .unwrap();
    assert_eq!(rows["total"], 1);
    let id = rows["models"][0]["id"].clone();
    assert_eq!(rows["models"][0]["downloaded"], true);
    assert_eq!(rows["models"][0]["probe"]["state"], "unknown");
    assert!(api
        .call("models_cancel", &json!({"id":id,"confirm":true}))
        .is_err());
    assert_eq!(std::fs::read(&path).unwrap(), crate::tests::PAYLOAD);
    let command = api.call("models_command", &json!({"id":id})).unwrap();
    assert!(command["command"]
        .as_str()
        .unwrap()
        .contains(" serve --model "));
    std::fs::rename(&path, tmp.path().join("test.partial")).unwrap();
    assert_eq!(api.call("models_refresh", &json!({})).unwrap()["total"], 0);
    assert!(api.call("models_status", &json!({"id":id})).is_err());
}

#[test]
fn matching_files_and_external_server_models_appear_once_each() {
    let tmp = tempdir().unwrap();
    let path = tmp.path().join("test.gguf");
    std::fs::write(&path, crate::tests::PAYLOAD).unwrap();
    let local = allpaka_model_hub::local_file_key(&path).unwrap();
    let (hub, listener) = crate::tests::listener();
    let addr = listener.local_addr().unwrap();
    let host = std::thread::spawn(move || {
        let (stream, header) = crate::tests::request(&listener);
        assert!(header.contains("get /v1/models"));
        let data = json!({"data":[
            {"id":"loaded","owned_by":"allpaka","allpaka_file_key":local},
            {"id":"external","owned_by":"allpaka","allpaka_file_key":"d".repeat(64)}
        ]});
        crate::tests::respond(stream, "200 OK", data.to_string().as_bytes());
    });
    let mut api = Api::testing(Client::private(
        Library::new(
            Store::open(tmp.path()).unwrap(),
            hub,
            vec![],
            vec![],
            Some(addr),
        )
        .unwrap(),
    ));
    let running = api
        .call("models_list", &json!({"scope":"running"}))
        .unwrap();
    host.join().unwrap();
    assert_eq!(running["total"], 2);
    assert_eq!(
        api.call("models_list", &json!({"scope":"downloaded"}))
            .unwrap()["total"],
        1
    );
    let external = api
        .call("models_list", &json!({"provider":"server"}))
        .unwrap();
    assert_eq!(external["total"], 1);
    let item = &external["models"][0];
    assert_eq!(item["name"], "external");
    assert_eq!(item["running"], true);
    assert_eq!(item["status"], "serving");
    assert!(item["path"].is_null() && item["downloaded"].is_null());
    for name in ["models_command", "models_probe", "models_download"] {
        assert!(api.call(name, &json!({"id":item["id"]})).is_err());
    }
}
