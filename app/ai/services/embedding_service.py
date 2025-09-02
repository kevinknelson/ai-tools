import sys, os, json
from dataclasses                                           import asdict
from datetime                                              import datetime
from pathlib                                               import Path
from typing                                                import List, Optional
from langchain_community.document_loaders                  import TextLoader, PyPDFLoader
from langchain_core.documents                              import Document
from langchain_core.embeddings                             import Embeddings
from langchain_community.vectorstores                      import VectorStore
from langchain.text_splitter                               import RecursiveCharacterTextSplitter
from app.ai.embedding_protocol                             import EmbeddingProtocol
from app.ai.vectorstore_protocol                           import VectorStoreProtocol
from app.ai.index_meta                                     import IndexMetadata, SimilarityConfig, IndexCompatibilityError

class EmbeddingService:
    def __init__(self):
        self._embeddingModel        : Optional[EmbeddingProtocol]      = None
        self._embeddings            : Optional[Embeddings]             = None
        self._adapter               : Optional[VectorStoreProtocol]    = None
        self._persist_path          : Optional[str]                    = None
        self._chunk_size            : int                              = 1000
        self._chunk_overlap         : int                              = 200
        self._documents             : List[Document]                   = []
        self._vectorstore           : Optional[VectorStore]            = None
        self.assets_dir             : Optional[Path]                   = None
        self.accepted_file_types    : List[str]                        = [".pdf", ".txt", ".md", ".csv", ".tsv"]

    @classmethod
    def with_config(cls,
            embeddingModel : EmbeddingProtocol,
            vectorStore    : VectorStoreProtocol,
            persist_path   : str,
            assets_dir     : Optional[str]
        ):
        inst                  = cls()
        inst._embeddingModel  = embeddingModel
        inst._adapter         = vectorStore
        inst._persist_path    = persist_path
        inst._chunk_size      = 1000
        inst._chunk_overlap   = 200
        inst.assets_dir       = Path(assets_dir) if assets_dir else None
        return inst

    def add_asset(self, tempFilePath: str):
        if( self.assets_dir is None ):
            raise ValueError("assets_dir is not configured for this EmbeddingService.")

        src = Path(tempFilePath)
        if( not src.exists() ):
            raise FileNotFoundError(f"Uploaded file not found: {src}")

        if( src.suffix.lower() not in self.accepted_file_types ):
            raise ValueError(f"Unsupported file type: {src.suffix}. Allowed: {', '.join(self.accepted_file_types)}")

        dest = self.assets_dir / src.name

        import shutil
        shutil.copy2(src, dest)

        print(f"📥 Added asset: {dest}")
        return str(dest)

    def load_assets(self):
        project_root    = Path().resolve()
        
        if( self.assets_dir is None ):
            raise ValueError("You cannot call load_assets unless you have defined the assets_dir (optional EmbeddingService parameter)")
        
        if( not (self.assets_dir).exists() ):
            raise FileNotFoundError(f"The assets_dir ({self.assets_dir}) could not be found.")
        
        if( str(project_root) not in sys.path ):
            sys.path.insert(0, str(project_root))

        files       = [str(p) for p in self.assets_dir.glob("*") if p.suffix.lower() in self.accepted_file_types]

        if not files:
            raise FileNotFoundError(f"No acceptable file types found in {self.assets_dir}")
        
        print(f"Found {len(files)} file(s) in {self.assets_dir}")
        
        for f in files:
            print(" -", Path(f).name)

        self.load_from_paths(*files)
        print("✅ Index built at _local-storage/chat-index")

        return self

    def set_chunk_size(self, size: int, overlap: int):
        self._chunk_size     = size
        self._chunk_overlap  = overlap
        return self
      
    def load_documents(self, documents: List[Document]):
        self._documents.extend(documents)
        return self

    def load_from_paths(self, *file_paths: str):
        docs: List[Document] = []
        for path in file_paths:
            ext = os.path.splitext(path)[-1].lower()

            # Text and PDF (existing behavior)
            if ext in (".md", ".txt"):
                loader = TextLoader(path)
                try:
                    docs.extend(loader.load())
                except Exception as e:
                    print(f"❌ Failed to load {path}: {e}")
                continue

            if ext == ".pdf":
                loader = PyPDFLoader(path)
                try:
                    docs.extend(loader.load())
                except Exception as e:
                    print(f"❌ Failed to load {path}: {e}")
                continue

            # NEW: CSV / TSV via pandas (one Document per row; JSON page_content)
            if ext in (".csv", ".tsv"):
                try:
                    import pandas as pd  # local import to avoid changing global imports
                except Exception as e:
                    print("❌ pandas is required to load CSV/TSV files. Try: pip install pandas")
                    continue

                delimiter = "\t" if ext == ".tsv" else ","
                try:
                    df = pd.read_csv(path, delimiter=delimiter, encoding="utf-8")
                except UnicodeDecodeError:
                    # fallback for tricky encodings / malformed lines
                    try:
                        df = pd.read_csv(path, delimiter=delimiter, engine="python", on_bad_lines="skip")
                    except Exception as e:
                        print(f"❌ Failed to load {path}: {e}")
                        continue
                except Exception as e:
                    print(f"❌ Failed to load {path}: {e}")
                    continue

                # Create one Document per row; store file + row index in metadata
                for i, row in df.iterrows():
                    content = json.dumps(row.to_dict(), ensure_ascii=False)
                    docs.append(
                        Document(
                            page_content=content,
                            metadata={
                                "source": path,
                                "row_index": int(i),
                                "format": "tsv" if ext == ".tsv" else "csv",
                            },
                        )
                    )
                continue

            print(f"⚠️ Skipping unsupported file type: {path}")

        self._documents.extend(docs)
        print(f"📄 Loaded {len(docs)} documents from {len(file_paths)} file(s). Total documents: {len(self._documents)}")
        return self


    def embed(self):
        assert self._embeddingModel is not None, "embeddingModel not configured"
        assert self._adapter        is not None, "vectorStore adapter not configured"
        assert self._persist_path   is not None, "persist_path not configured"

        if self._embeddings is None:
            self._embeddings = self._embeddingModel.get_client()

        if not self._documents:
            raise ValueError("No documents loaded. Call load_documents(...) or load_from_paths(...) before embed().")

        splitter   = RecursiveCharacterTextSplitter(chunk_size=self._chunk_size, chunk_overlap=self._chunk_overlap)
        chunks     = splitter.split_documents(self._documents)

        if os.path.exists(self._persist_path):
            import shutil
            print(f"♻️ Overwriting existing index at {self._persist_path}")
            shutil.rmtree(self._persist_path)

        os.makedirs(self._persist_path, exist_ok=True)
        store      = self._adapter.from_documents(chunks, self._embeddings, self._persist_path)

        self._save_index_meta(
            store_name = type(store).__name__,
            dims       = self._embeddingModel.get_dims(),
            sim        = self._embeddingModel.similarity,
            model_id   = self._embeddingModel.model_id,
            provider   = self._embeddingModel.provider,
            extra      = {"adapter": type(self._adapter).__name__},
        )

        self._adapter.persist(store, self._persist_path)
        self._vectorstore = store
        return self


    def get_vectorstore(self) -> VectorStore:
        if self._vectorstore is None:
            assert self._embeddingModel is not None, "embeddingModel not configured"
            assert self._adapter        is not None, "vectorStore adapter not configured"
            assert self._persist_path   is not None, "persist_path not configured"

            if self._embeddings is None:
                self._embeddings = self._embeddingModel.get_client()

            meta = self._load_index_meta()
            self._assert_compatible(meta)
            self._vectorstore = self._adapter.load(self._persist_path, self._embeddings)
        return self._vectorstore

    def _meta_path(self) -> str:
        return os.path.join(self._persist_path, "index_meta.json")

    def _save_index_meta(self, *, store_name: str, dims: int, sim: SimilarityConfig,
                         model_id: str, provider: str, extra: dict):
        meta = IndexMetadata(
            store              = store_name,
            embedding_model_id = model_id,
            provider           = provider,
            dims               = dims,
            metric             = sim.metric,
            normalized         = sim.normalize,
            created_at         = datetime.utcnow().isoformat(timespec="seconds") + "Z",
            extra              = extra or {},
        )
        with open(self._meta_path(), "w", encoding="utf-8") as f:
            json.dump(asdict(meta), f, ensure_ascii=False, indent=2)

    def _load_index_meta(self) -> IndexMetadata:
        path = self._meta_path()
        if not os.path.exists(path):
            raise IndexCompatibilityError("Missing index_meta.json; cannot validate compatibility.")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return IndexMetadata(**data)

    def _assert_compatible(self, meta: IndexMetadata):
        sim = self._embeddingModel.similarity
        cur_dims, cur_metric, cur_norm = self._embeddingModel.get_dims(), sim.metric, sim.normalize

        errors = []
        if cur_dims  != meta.dims:       errors.append(f"dims {cur_dims} != {meta.dims}")
        if cur_metric!= meta.metric:     errors.append(f"metric {cur_metric} != {meta.metric}")
        if cur_norm  != meta.normalized: errors.append(f"normalized {cur_norm} != {meta.normalized}")

        if errors:
            raise IndexCompatibilityError(
                "Index incompatible:\n  - " + "\n  - ".join(errors) +
                f"\n\nStored meta: model={meta.embedding_model_id} provider={meta.provider} store={meta.store}"
            )
