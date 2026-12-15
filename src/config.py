# src/config.py
# Environment Settings
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field

class DatabaseSettings(BaseSettings):
    # --- THE FIX: This is how Pydantic v2 reads .env files ---
    model_config = SettingsConfigDict(env_file='.env', env_file_encoding='utf-8', extra='ignore')

    """Database connection settings."""
    user: str = Field(..., alias='DB_USER')
    password: str = Field(..., alias='DB_PASSWORD')
    host: str = Field('localhost', alias='DB_HOST')
    port: int = Field(3306, alias='DB_PORT')
    database: str = Field(..., alias='DB_NAME')
    pool_size: int = Field(10, alias='DB_POOL_SIZE')
    max_overflow: int = Field(5, alias='DB_MAX_OVERFLOW')

    @property
    def url(self) -> str:
        """Constructs the database connection URL."""
        return f"mysql+pymysql://{self.user}:{self.password}@{self.host}:{self.port}/{self.database}"

# Initialize the config object
db_config = DatabaseSettings()