//! A network worker exposes only the authenticated Swarm API. Studio itself
//! stays on loopback, including on machines running a worker.
use super::{discovery, key, routes, App};
use crate::StudioOptions;
use anyhow::{bail, Context, Result};
use hyper_util::{rt::TokioIo, service::TowerToHyperService};
use std::{path::PathBuf, sync::Arc, time::Duration};
use tokio::{net::TcpListener, sync::Semaphore, time::timeout};
use tokio_rustls::{
    rustls::{
        pki_types::{pem::PemObject, CertificateDer, PrivateKeyDer},
        ServerConfig,
    },
    TlsAcceptor,
};

pub(crate) fn validate_server(opts: &StudioOptions) -> Result<()> {
    if opts.worker_cert.is_some() != opts.worker_key.is_some() {
        bail!("Supply both --worker-cert and --worker-key");
    }
    if opts.lan && (opts.worker_cert.is_some() || !opts.bind.is_ipv4()) {
        bail!("--lan uses automatic TLS and needs an IPv4 bind");
    }
    if !opts.lan && !opts.bind.ip().is_loopback() && opts.worker_cert.is_none() {
        bail!("A network worker requires --worker-cert and --worker-key. For SSH forwarding use a loopback bind.");
    }
    key()?;
    Ok(())
}

/// An optional private CA is scoped to worker traffic. It is never added to
/// provider connections, and hostname and certificate verification stay on.
pub(super) fn client(default: &reqwest::Client) -> Result<reqwest::Client> {
    let Some(path) = std::env::var_os("ALLPAKA_CLUSTER_CA") else {
        return Ok(default.clone());
    };
    let bytes = std::fs::read(path).context("Cannot read ALLPAKA_CLUSTER_CA")?;
    let certs = reqwest::Certificate::from_pem_bundle(&bytes)?;
    if certs.is_empty() {
        bail!("ALLPAKA_CLUSTER_CA contains no certificates");
    }
    let mut builder = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .redirect(reqwest::redirect::Policy::none());
    for cert in certs {
        builder = builder.add_root_certificate(cert);
    }
    Ok(builder.build()?)
}

pub(crate) async fn serve(
    app: App,
    listener: TcpListener,
    lan: bool,
    certificate: Option<PathBuf>,
    private_key: Option<PathBuf>,
) -> Result<()> {
    let address = listener.local_addr()?;
    let data = app.data.clone();
    let service = routes().with_state(app);
    let (chain, key) = if lan {
        let identity = discovery::identity(&data, address)?;
        let cert = identity.certificate.clone();
        let private = identity.private_key.clone_key();
        let responder = identity.responder().await?;
        tokio::spawn(responder);
        (vec![cert], private)
    } else if let (Some(cert), Some(private)) = (certificate, private_key) {
        let chain =
            CertificateDer::pem_file_iter(cert)?.collect::<std::result::Result<Vec<_>, _>>()?;
        let key =
            PrivateKeyDer::from_pem_file(private).context("Cannot load worker TLS private key")?;
        (chain, key)
    } else {
        if !address.ip().is_loopback() {
            bail!("Plain HTTP workers require a loopback bind");
        }
        eprintln!("allpaka worker · http://{address} · loopback");
        axum::serve(listener, service).await?;
        return Ok(());
    };
    let config = ServerConfig::builder_with_provider(Arc::new(
        tokio_rustls::rustls::crypto::ring::default_provider(),
    ))
    .with_safe_default_protocol_versions()?
    .with_no_client_auth()
    .with_single_cert(chain, key)?;
    let acceptor = TlsAcceptor::from(Arc::new(config));
    let connections = Arc::new(Semaphore::new(64));
    eprintln!(
        "allpaka worker · https://{address} · TLS{}",
        if lan { " · LAN discovery" } else { "" }
    );
    loop {
        let permit = connections.clone().acquire_owned().await?;
        let (socket, _) = listener.accept().await?;
        let acceptor = acceptor.clone();
        let service = TowerToHyperService::new(service.clone());
        tokio::spawn(async move {
            let _permit = permit;
            let Ok(Ok(stream)) = timeout(Duration::from_secs(10), acceptor.accept(socket)).await
            else {
                return;
            };
            let mut builder = hyper::server::conn::http1::Builder::new();
            builder
                .keep_alive(false)
                .timer(hyper_util::rt::TokioTimer::new())
                .header_read_timeout(Duration::from_secs(10));
            let connection = builder.serve_connection(TokioIo::new(stream), service);
            let _ = timeout(Duration::from_secs(310), connection).await;
        });
    }
}
