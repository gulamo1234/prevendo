from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, Dict, List
import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta
import requests
import asyncio
import uvicorn
import ta
import warnings
from contextlib import asynccontextmanager
import logging

warnings.filterwarnings('ignore')

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Modelos Pydantic
class TradingSignal(BaseModel):
    timestamp: datetime
    symbol: str
    price_current: float
    price_previous: float
    price_predicted: float
    variation_current: float
    variation_predicted: float
    direction: str
    probability: float
    signal_type: str
    entry_price: float
    stop_loss: float
    stop_limit: float
    take_profit: float
    risk_reward_ratio: float
    technical_indicators: Dict
    recommendation: str

class MarketData(BaseModel):
    symbol: str
    interval: str
    limit: int = 365

class StopLossConfig(BaseModel):
    atr_multiplier: float = 2.0
    percentage: Optional[float] = None
    fixed_amount: Optional[float] = None

class TakeProfitConfig(BaseModel):
    atr_multiplier: float = 3.0
    percentage: Optional[float] = None
    fixed_amount: Optional[float] = None

class TradingConfig(BaseModel):
    stop_loss: StopLossConfig
    take_profit: TakeProfitConfig
    risk_tolerance: float = 0.02  # 2% do capital
    min_probability: float = 0.60

# Variáveis globais
modelo = None
scaler = None
trading_data = {}
monitoring_active = False

# Lifecycle manager
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    global modelo, scaler
    try:
        modelo = joblib.load('modelo_avancado.joblib')
        scaler = joblib.load('scaler_avancado.joblib')
        logger.info("Modelo e scaler carregados com sucesso")
    except Exception as e:
        logger.error(f"Erro ao carregar modelo: {e}")
    
    yield
    
    # Shutdown
    logger.info("Aplicação sendo encerrada")

# Criar aplicação FastAPI
app = FastAPI(
    title="Advanced Trading Bot API",
    description="API para análise técnica e sugestões de trading com stop loss/limit",
    version="1.0.0",
    lifespan=lifespan
)

# Configurar CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def calcular_indicadores_avancados(df):
    """Calcula indicadores técnicos avançados"""
    try:
        # Indicadores de Tendência
        df['ema_9'] = ta.trend.ema_indicator(df['close'], window=9)
        df['ema_21'] = ta.trend.ema_indicator(df['close'], window=21)
        df['ema_50'] = ta.trend.ema_indicator(df['close'], window=50)
        df['ema_200'] = ta.trend.ema_indicator(df['close'], window=200)
        
        # MACD
        macd = ta.trend.MACD(df['close'])
        df['macd'] = macd.macd()
        df['macd_signal'] = macd.macd_signal()
        df['macd_diff'] = macd.macd_diff()
        
        # RSI
        df['rsi'] = ta.momentum.rsi(df['close'], window=14)
        df['rsi_ma'] = ta.momentum.rsi(df['close'], window=14).rolling(window=5).mean()
        
        # Estocástico
        stoch = ta.momentum.StochasticOscillator(df['high'], df['low'], df['close'])
        df['stoch_k'] = stoch.stoch()
        df['stoch_d'] = stoch.stoch_signal()
        
        # Bollinger Bands
        bollinger = ta.volatility.BollingerBands(df['close'])
        df['bb_high'] = bollinger.bollinger_hband()
        df['bb_low'] = bollinger.bollinger_lband()
        df['bb_mid'] = bollinger.bollinger_mavg()
        df['bb_width'] = (df['bb_high'] - df['bb_low']) / df['bb_mid']
        
        # ATR
        df['atr'] = ta.volatility.average_true_range(df['high'], df['low'], df['close'])
        
        # Volume
        df['volume_ma'] = df['volume'].rolling(window=20).mean()
        df['volume_ratio'] = df['volume'] / df['volume_ma']
        
        # Momentum
        df['mom'] = ta.momentum.roc(df['close'], window=10)
        df['mom_ma'] = df['mom'].rolling(window=5).mean()
        
        # ADX
        adx = ta.trend.ADXIndicator(df['high'], df['low'], df['close'])
        df['adx'] = adx.adx()
        df['adx_pos'] = adx.adx_pos()
        df['adx_neg'] = adx.adx_neg()
        
        # CCI
        df['cci'] = ta.trend.cci(df['high'], df['low'], df['close'])
        
        # Williams %R
        df['williams_r'] = ta.momentum.williams_r(df['high'], df['low'], df['close'])
        
        # Money Flow Index
        df['mfi'] = ta.volume.money_flow_index(
            high=df['high'],
            low=df['low'],
            close=df['close'],
            volume=df['volume'],
            window=14
        )
        
        # On Balance Volume
        df['obv'] = ta.volume.on_balance_volume(df['close'], df['volume'])
        
        # Chaikin Money Flow
        df['cmf'] = ta.volume.chaikin_money_flow(
            high=df['high'],
            low=df['low'],
            close=df['close'],
            volume=df['volume'],
            window=20
        )
        
        return df
    except Exception as e:
        logger.error(f"Erro ao calcular indicadores: {e}")
        return df

def preparar_dados_avancados(df):
    """Prepara os dados para o modelo avançado"""
    try:
        # Converter preços para float
        for col in ['open', 'high', 'low', 'close', 'volume']:
            df[col] = df[col].astype(float)
        
        # Calcular retornos
        df['retorno'] = df['close'].pct_change()
        df['retorno_5'] = df['close'].pct_change(periods=5)
        df['retorno_10'] = df['close'].pct_change(periods=10)
        df['retorno_20'] = df['close'].pct_change(periods=20)
        
        # Calcular indicadores avançados
        df = calcular_indicadores_avancados(df)
        
        # Criar features de tendência
        df['tendencia_curta'] = (df['close'] > df['ema_9']).astype(int)
        df['tendencia_media'] = (df['close'] > df['ema_21']).astype(int)
        df['tendencia_longa'] = (df['close'] > df['ema_200']).astype(int)
        
        # Criar features de momentum
        df['momentum_positivo'] = (df['mom'] > 0).astype(int)
        df['rsi_sobrecomprado'] = (df['rsi'] > 70).astype(int)
        df['rsi_sobrevendido'] = (df['rsi'] < 30).astype(int)
        
        # Criar features de volatilidade
        df['volatilidade_alta'] = (df['atr'] > df['atr'].rolling(window=20).mean()).astype(int)
        
        # Criar features de volume
        df['volume_alto'] = (df['volume_ratio'] > 1.5).astype(int)
        df['mfi_alto'] = (df['mfi'] > 80).astype(int)
        df['mfi_baixo'] = (df['mfi'] < 20).astype(int)
        
        # Preencher valores NaN
        binary_features = [
            'tendencia_curta', 'tendencia_media', 'tendencia_longa',
            'momentum_positivo', 'rsi_sobrecomprado', 'rsi_sobrevendido',
            'volatilidade_alta', 'volume_alto', 'mfi_alto', 'mfi_baixo'
        ]
        df[binary_features] = df[binary_features].fillna(0)
        
        # Preencher indicadores técnicos
        technical_indicators = [
            'rsi', 'macd', 'macd_signal', 'macd_diff',
            'stoch_k', 'stoch_d', 'adx', 'adx_pos', 'adx_neg',
            'cci', 'williams_r', 'mfi', 'cmf'
        ]
        for indicator in technical_indicators:
            df[indicator] = df[indicator].fillna(df[indicator].rolling(window=5, min_periods=1).mean())
        
        df = df.fillna(0)
        
        return df
    except Exception as e:
        logger.error(f"Erro na preparação dos dados: {e}")
        return None


async def obter_dados_mercado(symbol='BNBUSDT', interval='5m', limite=365):
    """Obtém dados do endpoint próprio"""
    url = f'https://prevendo.vercel.app/market-data/{symbol}?interval={interval}&limit={limite}'
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        if not data or "data" not in data:
            raise ValueError("Nenhum dado recebido do endpoint")
        df = pd.DataFrame(data["data"])
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df
    except Exception as e:
        logger.error(f"Erro ao obter dados do endpoint: {e}")
        return None


def calcular_stop_loss_limit(price: float, atr: float, direction: str, config: TradingConfig):
    """Calcula stop loss e stop limit baseado na configuração"""
    if direction.upper() == "COMPRA":
        # Para compra: stop loss abaixo do preço
        if config.stop_loss.fixed_amount:
            stop_loss = price - config.stop_loss.fixed_amount
        elif config.stop_loss.percentage:
            stop_loss = price * (1 - config.stop_loss.percentage / 100)
        else:
            stop_loss = price - (config.stop_loss.atr_multiplier * atr)
        
        # Take profit acima do preço
        if config.take_profit.fixed_amount:
            take_profit = price + config.take_profit.fixed_amount
        elif config.take_profit.percentage:
            take_profit = price * (1 + config.take_profit.percentage / 100)
        else:
            take_profit = price + (config.take_profit.atr_multiplier * atr)
            
        # Stop limit (geralmente 0.1-0.5% abaixo do stop loss)
        stop_limit = stop_loss * 0.999
        
    else:  # VENDA
        # Para venda: stop loss acima do preço
        if config.stop_loss.fixed_amount:
            stop_loss = price + config.stop_loss.fixed_amount
        elif config.stop_loss.percentage:
            stop_loss = price * (1 + config.stop_loss.percentage / 100)
        else:
            stop_loss = price + (config.stop_loss.atr_multiplier * atr)
        
        # Take profit abaixo do preço
        if config.take_profit.fixed_amount:
            take_profit = price - config.take_profit.fixed_amount
        elif config.take_profit.percentage:
            take_profit = price * (1 - config.take_profit.percentage / 100)
        else:
            take_profit = price - (config.take_profit.atr_multiplier * atr)
            
        # Stop limit (geralmente 0.1-0.5% acima do stop loss)
        stop_limit = stop_loss * 1.001
    
    return stop_loss, stop_limit, take_profit

def analisar_confirmadores_tecnicos(df, direction: str):
    """Analisa confirmadores técnicos para validar o sinal"""
    try:
        if len(df) == 0:
            return False, "Dados insuficientes"
        
        rsi = float(df['rsi'].iloc[-1])
        macd = float(df['macd'].iloc[-1])
        macd_signal = float(df['macd_signal'].iloc[-1])
        stoch_k = float(df['stoch_k'].iloc[-1])
        stoch_d = float(df['stoch_d'].iloc[-1])
        cci = float(df['cci'].iloc[-1])
        cmf = float(df['cmf'].iloc[-1])
        volume_ratio = float(df['volume_ratio'].iloc[-1])
        
        if direction == "COMPRA":
            confirmadores = [
                rsi < 70,  # Não sobrecomprado
                macd > macd_signal,  # Momentum positivo
                stoch_k > stoch_d,  # Estocástico em alta
                cci > 0,  # CCI positivo
                cmf > 0,  # Fluxo de dinheiro positivo
                volume_ratio > 1.2  # Volume acima da média
            ]
        else:  # VENDA
            confirmadores = [
                rsi > 30,  # Não sobrevendido
                macd < macd_signal,  # Momentum negativo
                stoch_k < stoch_d,  # Estocástico em baixa
                cci < 0,  # CCI negativo
                cmf < 0,  # Fluxo de dinheiro negativo
                volume_ratio > 1.2  # Volume acima da média
            ]
        
        confirmadores_positivos = sum(confirmadores)
        total_confirmadores = len(confirmadores)
        
        # Pelo menos 4 de 6 confirmadores devem estar alinhados
        sinal_valido = confirmadores_positivos >= 4
        
        detalhes = f"Confirmadores: {confirmadores_positivos}/{total_confirmadores}"
        
        return sinal_valido, detalhes
        
    except Exception as e:
        logger.error(f"Erro na análise de confirmadores: {e}")
        return False, f"Erro: {e}"

# Endpoints da API

@app.get("/")
async def root():
    return {"message": "Advanced Trading Bot API", "status": "active"}

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now(),
        "model_loaded": modelo is not None,
        "scaler_loaded": scaler is not None
    }

@app.post("/analyze/{symbol}", response_model=TradingSignal)
async def analyze_symbol(
    symbol: str,
    interval: str = "5m",
    config: Optional[TradingConfig] = None
):
    """Analisa um símbolo e retorna sinal de trading com stop loss/limit"""
    
    if modelo is None or scaler is None:
        raise HTTPException(status_code=503, detail="Modelo não carregado")
    
    if config is None:
        config = TradingConfig(
            stop_loss=StopLossConfig(),
            take_profit=TakeProfitConfig()
        )
    
    try:
        # Obter dados do endpoint próprio
        df = await obter_dados_mercado(symbol, interval)
        if df is None:
            raise HTTPException(status_code=502, detail="Erro ao obter dados do mercado")
        
        # Preparar dados
        df = preparar_dados_avancados(df)
        if df is None or len(df) == 0:
            raise HTTPException(status_code=500, detail="Erro na preparação dos dados")
        
        # Features do modelo
        features = [
            'retorno', 'retorno_5', 'retorno_10', 'retorno_20',
            'ema_9', 'ema_21', 'ema_50', 'ema_200',
            'macd', 'macd_signal', 'macd_diff',
            'rsi', 'rsi_ma', 'rsi_sobrecomprado', 'rsi_sobrevendido',
            'stoch_k', 'stoch_d',
            'bb_high', 'bb_low', 'bb_mid', 'bb_width',
            'atr', 'volatilidade_alta',
            'volume_ratio', 'volume_ma', 'volume_alto',
            'mom', 'mom_ma', 'momentum_positivo',
            'adx', 'adx_pos', 'adx_neg',
            'cci', 'williams_r',
            'mfi', 'mfi_alto', 'mfi_baixo',
            'obv', 'cmf',
            'tendencia_curta', 'tendencia_media', 'tendencia_longa'
        ]
        
        # Fazer previsão
        ultima_linha = df[features].iloc[-1:].values
        ultima_linha_scaled = scaler.transform(ultima_linha)
        
        previsao = modelo.predict(ultima_linha_scaled)
        probabilidade = modelo.predict_proba(ultima_linha_scaled)
        
        # Dados atuais
        preco_atual = float(df['close'].iloc[-1])
        preco_anterior = float(df['close'].iloc[-2])
        atr = float(df['atr'].iloc[-1])
        
        # Calcular previsões
        variacao_atual = ((preco_atual - preco_anterior) / preco_anterior) * 100
        
        direction = "COMPRA" if previsao[0] == 1 else "VENDA"
        probability = float(max(probabilidade[0]))
        
        if previsao[0] == 1:
            preco_previsto = preco_atual * (1 + (atr/preco_atual))
        else:
            preco_previsto = preco_atual * (1 - (atr/preco_atual))
            
        variacao_prevista = ((preco_previsto - preco_atual) / preco_atual) * 100
        
        # Calcular stop loss, stop limit e take profit
        stop_loss, stop_limit, take_profit = calcular_stop_loss_limit(
            preco_atual, atr, direction, config
        )
        
        # Calcular risco/retorno
        if direction == "COMPRA":
            risco = abs(preco_atual - stop_loss) / preco_atual
            retorno = abs(take_profit - preco_atual) / preco_atual
        else:
            risco = abs(stop_loss - preco_atual) / preco_atual
            retorno = abs(preco_atual - take_profit) / preco_atual
        
        risk_reward_ratio = retorno / risco if risco > 0 else 0
        
        # Analisar confirmadores técnicos
        sinal_valido, detalhes_confirmadores = analisar_confirmadores_tecnicos(df, direction)
        
        # Determinar recomendação
        if probability >= config.min_probability and sinal_valido:
            recommendation = f"EXECUTAR {direction}"
            signal_type = "STRONG"
        elif probability >= (config.min_probability - 0.1):
            recommendation = "AGUARDAR CONFIRMAÇÃO"
            signal_type = "MODERATE"
        else:
            recommendation = "AGUARDAR"
            signal_type = "WEAK"
        
        # Indicadores técnicos
        technical_indicators = {
            "rsi": float(df['rsi'].iloc[-1]),
            "macd": float(df['macd'].iloc[-1]),
            "macd_signal": float(df['macd_signal'].iloc[-1]),
            "stoch_k": float(df['stoch_k'].iloc[-1]),
            "stoch_d": float(df['stoch_d'].iloc[-1]),
            "adx": float(df['adx'].iloc[-1]),
            "cci": float(df['cci'].iloc[-1]),
            "williams_r": float(df['williams_r'].iloc[-1]),
            "mfi": float(df['mfi'].iloc[-1]),
            "cmf": float(df['cmf'].iloc[-1]),
            "atr": atr,
            "volume_ratio": float(df['volume_ratio'].iloc[-1]),
            "confirmadores": detalhes_confirmadores
        }
        
        return TradingSignal(
            timestamp=datetime.now(),
            symbol=symbol,
            price_current=preco_atual,
            price_previous=preco_anterior,
            price_predicted=preco_previsto,
            variation_current=variacao_atual,
            variation_predicted=variacao_prevista,
            direction=direction,
            probability=probability,
            signal_type=signal_type,
            entry_price=preco_atual,
            stop_loss=stop_loss,
            stop_limit=stop_limit,
            take_profit=take_profit,
            risk_reward_ratio=risk_reward_ratio,
            technical_indicators=technical_indicators,
            recommendation=recommendation
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Erro na análise: {e}")
        raise HTTPException(status_code=500, detail=f"Erro interno: {str(e)}")

@app.get("/symbols")
async def get_available_symbols():
    """Retorna lista de símbolos populares"""
    return {
        "popular_symbols": [
            "BTCUSDT", "ETHUSDT", "BNBUSDT", "ADAUSDT", "XRPUSDT",
            "SOLUSDT", "DOTUSDT", "LINKUSDT", "LTCUSDT", "BCHUSDT"
        ],
        "intervals": ["1m", "5m", "15m", "1h", "4h", "1d"]
    }

@app.get("/market-data/{symbol}")
async def get_market_data(symbol: str, interval: str = "5m", limit: int = 100):
    """Obtém dados de mercado históricos"""
    try:
        df = await obter_dados_mercado(symbol, interval, limit)
        if df is None:
            raise HTTPException(status_code=502, detail="Erro ao obter dados do mercado")
        
        # Converter para formato JSON
        data = []
        for _, row in df.head(limit).iterrows():
            data.append({
                "timestamp": row['timestamp'],
                "open": float(row['open']),
                "high": float(row['high']),
                "low": float(row['low']),
                "close": float(row['close']),
                "volume": float(row['volume'])
            })
        
        return {
            "symbol": symbol,
            "interval": interval,
            "data": data,
            "count": len(data)
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )