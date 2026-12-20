/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

fn main() {
    println!("cargo:rerun-if-changed=../helios/proto/continuations.proto");
    tonic_prost_build::configure()
        .build_client(true)
        .build_server(true)
        .compile_protos(&["../helios/proto/continuations.proto"], &["../helios/proto"])
        .expect("compile continuations gRPC protobuf schema");
}
